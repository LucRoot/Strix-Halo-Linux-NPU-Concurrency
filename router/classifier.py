#!/usr/bin/env python3
"""Reference request classifier for tri-surface (NPU/CPU/GPU) routing.

Classifies each incoming request into one of eight request classes using a
small model served by AMD Lemonade / FastFlowLM on the XDNA NPU
(OpenAI-compatible API, default http://127.0.0.1:13305):

    1 simple factual / lookup        -> CPU
    2 code snippet / small edit      -> CPU
    3 quick draft / reply            -> CPU
    4 analysis / structured extract  -> CPU
    5 complex reasoning, one model   -> GPU
    6 multi-model deliberation       -> GPU
    7 voice input                    -> NPU
    8 batch job                      -> split GPU + CPU

Designed to run ADVISORY-ONLY (shadow mode): classifications are logged for
divergence analysis while a deterministic dispatcher keeps routing. Promote
to enforcing only after the >92% accuracy gate passes (see docs/RESULTS.md
for why a 1.7B classifier does not pass it).

Fail-open: any error (router down, timeout, unparseable output) returns an
``{"ok": False, ...}`` dict and never blocks or alters the request.

Stdlib-only: no third-party dependencies.

Env knobs (all optional):
    ROUTER_ENABLED            1/0 (default 1)
    ROUTER_URL                default http://127.0.0.1:13305/api/v1/chat/completions
    ROUTER_MODEL              default user.<your-npu2-model>
    ROUTER_TIMEOUT_S          default 25.0
    ROUTER_MAX_TOKENS         default 640  (thinking FLM build: think + answer)
    ROUTER_RETRY_MAX_TOKENS   default 256  (JSON-only corrective retry)
    ROUTER_MAX_QUERY_CHARS    default 2000
    ROUTER_DIVERGENCE_LOG     default ./var/router_divergence.jsonl
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_DIVERGENCE_LOG = Path("var/router_divergence.jsonl")

_ENABLED = os.environ.get("ROUTER_ENABLED", "1").strip().lower() not in (
    "0", "false", "no", "off",
)
_ROUTER_URL = os.environ.get(
    "ROUTER_URL", "http://127.0.0.1:13305/api/v1/chat/completions"
)
_ROUTER_MODEL = os.environ.get("ROUTER_MODEL", "user.<your-npu2-model>")
_TIMEOUT_S = float(os.environ.get("ROUTER_TIMEOUT_S", "25.0"))
# Thinking FLM builds always emit <think> reasoning before the JSON answer,
# so the budget must cover both; 384 truncated the answer JSON on long tasks.
_MAX_TOKENS = int(os.environ.get("ROUTER_MAX_TOKENS", "640"))
_RETRY_MAX_TOKENS = int(os.environ.get("ROUTER_RETRY_MAX_TOKENS", "256"))
_MAX_QUERY_CHARS = int(os.environ.get("ROUTER_MAX_QUERY_CHARS", "2000"))

# Static routing table: request class -> surface.
CLASS_ROUTES = {
    1: "cpu",
    2: "cpu",
    3: "cpu",
    4: "cpu",
    5: "gpu",
    6: "gpu",
    7: "npu",
    8: "split",
}

_VALID_HINTS = ("normal", "downgrade_to_cpu")

_SYSTEM_PROMPT = (
    "You are a request router for a multi-model inference fleet. "
    "Classify the incoming request into exactly one class:\n"
    "1 - Simple factual, lookup\n"
    "2 - Code snippet, small edit\n"
    "3 - Quick draft, reply\n"
    "4 - Analysis, structured extraction\n"
    "5 - Complex reasoning, single strong model\n"
    "6 - Multi-model deliberation\n"
    "7 - Voice input\n"
    "8 - Batch job\n"
    "Also emit bandwidth_budget_hint: \"downgrade_to_cpu\" if the request is "
    "borderline class 4/5 and should avoid the GPU when it is busy, else "
    "\"normal\".\n"
    "Think briefly (no more than two short sentences of reasoning), then "
    "return ONLY a single JSON object with keys: query_class (int), "
    "confidence (float 0-1), bandwidth_budget_hint (\"normal\" or "
    "\"downgrade_to_cpu\"), reasoning (one short sentence)."
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _strip_reasoning(text: str) -> str:
    """Remove ``<think>`` blocks (thinking builds always emit them) and fences."""
    text = _THINK_RE.sub("", text or "")
    # Truncated generation can leave an unclosed think block; drop the tail.
    idx = text.lower().find("<think>")
    if idx != -1:
        text = text[:idx]
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def _extract_first_json_object(text: str) -> dict[str, Any]:
    """Return the first balanced JSON object in ``text`` (brace-aware scan)."""
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object found in router output")
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : idx + 1])
    raise ValueError("unterminated JSON object in router output")


def _salvage_truncated(text: str) -> dict[str, Any]:
    """Recover a router answer whose JSON was truncated mid-generation.

    The router schema is flat and ``reasoning`` is its last key, so truncation
    almost always lands inside the reasoning string. Dropping the tail from
    ``\"reasoning\"`` onward and closing the object recovers the decision keys
    (query_class, confidence, bandwidth_budget_hint). Raises ValueError when
    the truncation is too early to salvage.
    """
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object found in router output")
    head = text[start:]
    idx = head.rfind('"reasoning"')
    if idx == -1:
        raise ValueError("unterminated JSON object and no reasoning key to salvage")
    candidate = head[:idx].rstrip().rstrip(",") + "}"
    return json.loads(candidate)


def _coerce_classification(data: dict[str, Any]) -> dict[str, Any]:
    """Validate/normalize a parsed router payload; raise ValueError if unusable."""
    try:
        query_class = int(data.get("query_class"))
    except (TypeError, ValueError):
        raise ValueError(f"query_class not an integer: {data.get('query_class')!r}")
    if query_class not in CLASS_ROUTES:
        raise ValueError(f"query_class out of range: {query_class}")
    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    hint = str(data.get("bandwidth_budget_hint", "normal")).strip().lower()
    if hint not in _VALID_HINTS:
        hint = "normal"
    return {
        "ok": True,
        "query_class": query_class,
        "confidence": confidence,
        "bandwidth_budget_hint": hint,
        "reasoning": str(data.get("reasoning", "")).strip()[:500],
        "would_route": CLASS_ROUTES[query_class],
    }


def _post(messages: list[dict[str, str]], max_tokens: int) -> dict[str, Any]:
    """POST a chat completion to the Lemonade router endpoint. Raises on error."""
    payload = json.dumps(
        {
            "model": _ROUTER_MODEL,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        _ROUTER_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response:
        return json.loads(response.read().decode("utf-8"))


def classify_request(
    query: str,
    request_type: str = "",
    request_id: str | None = None,
) -> dict[str, Any] | None:
    """Classify ``query`` with the NPU router. Fail-open: never raises.

    Returns ``None`` when the router is disabled, an ``{"ok": True, ...}``
    classification on success, or ``{"ok": False, "error": ...}`` on any
    failure so the caller can record router health without branching.
    """
    if not _ENABLED:
        return None
    started = time.monotonic()
    query = (query or "")[:_MAX_QUERY_CHARS]

    def _parse_content(content: str) -> tuple[dict[str, Any], bool]:
        """Return ``(data, salvaged)`` from router content; raise ValueError if unusable."""
        cleaned = _strip_reasoning(content)
        try:
            return _extract_first_json_object(cleaned), False
        except ValueError:
            return _salvage_truncated(cleaned), True

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Request to classify (type: {request_type or 'general'}):\n{query}"
            ),
        },
    ]
    try:
        body = _post(messages, _MAX_TOKENS)
        model = body.get("model") or _ROUTER_MODEL
        content = body["choices"][0]["message"].get("content") or ""
        retried = False
        try:
            data, salvaged = _parse_content(content)
        except ValueError:
            # Thinking builds can let a long <think> exhaust the token budget
            # before the answer JSON is emitted. One corrective retry with a
            # short budget that leaves no room for reasoning.
            retried = True
            retry_messages = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Classify this request. Output ONLY the single JSON "
                        "object: no reasoning, no <think> tags, no prose.\n"
                        f"Request (type: {request_type or 'general'}):\n{query}"
                    ),
                },
            ]
            body = _post(retry_messages, _RETRY_MAX_TOKENS)
            content = body["choices"][0]["message"].get("content") or ""
            data, salvaged = _parse_content(content)
        result = _coerce_classification(data)
        result["salvaged"] = salvaged
        result["retried"] = retried
        result["latency_ms"] = round((time.monotonic() - started) * 1000, 1)
        result["model"] = model
        result["classified_at"] = datetime.now(timezone.utc).isoformat()
        return result
    except Exception as exc:
        latency_ms = round((time.monotonic() - started) * 1000, 1)
        logger.warning(
            "Router classification failed for %s (fail-open, %.0fms): %s",
            request_id or "unknown-request",
            latency_ms,
            exc,
        )
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}"[:300],
            "latency_ms": latency_ms,
            "classified_at": datetime.now(timezone.utc).isoformat(),
        }


def would_route_for(query_class: int | None) -> str | None:
    """Map a request class to its surface; ``None`` for unknown classes."""
    try:
        return CLASS_ROUTES.get(int(query_class)) if query_class is not None else None
    except (TypeError, ValueError):
        return None


def append_divergence(entry: dict[str, Any], path: Path | str | None = None) -> Path | None:
    """Append one divergence record to the JSONL log. Fail-silent (logs)."""
    target = Path(
        path or os.environ.get("ROUTER_DIVERGENCE_LOG", str(DEFAULT_DIVERGENCE_LOG))
    )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        return target
    except Exception as exc:
        logger.warning("Failed to append router divergence log %s: %s", target, exc)
        return None
