#!/usr/bin/env python3
"""Latency/quality probe for a Lemonade-hosted NPU router model.

Sanitized version of the probe used to verify the XDNA NPU tier
(2026-07-11: 36-39 tok/s decode, ~0.8s TTFT, 6/6 classification queries
correct while the iGPU ran at ~87%). Stdlib-only.

Usage:
    python3 scripts/npu_probe.py
    NPU_PROBE_URL=http://127.0.0.1:13305/api/v1/chat/completions \
    NPU_PROBE_MODEL=user.<your-npu2-model> python3 scripts/npu_probe.py
"""

import json
import os
import time
import urllib.request

URL = os.environ.get(
    "NPU_PROBE_URL", "http://127.0.0.1:13305/api/v1/chat/completions"
)
MODEL = os.environ.get("NPU_PROBE_MODEL", "user.<your-npu2-model>")

SYS = (
    "You are a request router for a multi-model inference fleet. Classify the "
    "request into exactly one class: 1=simple factual, 2=code snippet, "
    "3=quick draft, 4=analysis, 5=complex reasoning, 6=multi-model "
    "deliberation, 7=voice input, 8=batch job. Reply ONLY with compact JSON: "
    "{\"query_class\":N,\"confidence\":0.0,\"bandwidth_budget_hint\":\"normal\","
    "\"reasoning\":\"<10 words\"}"
)

QUERIES = [
    "What is the capital of France?",
    "Write a python one-liner to reverse a list",
    "Draft a two-sentence out-of-office reply",
    "Compare TCP vs UDP for a real-time game server",
    "Design a caching strategy for a multi-region LLM gateway",
    "Research the feasibility of ternary-weight LLMs on NPUs vs GPUs",
]


def call(query: str, extra: dict | None = None):
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYS},
            {"role": "user", "content": query},
        ],
        "temperature": 0,
        "max_tokens": 256,
    }
    if extra:
        body.update(extra)
    t0 = time.time()
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    dt = time.time() - t0
    u = d.get("usage", {})
    msg = d["choices"][0]["message"]
    out = msg.get("content") or msg.get("reasoning_content", "")
    return dt, u.get("prefill_duration_ttft"), u.get("decoding_speed_tps"), out.strip().replace("\n", " ")[:110]


print(f"{'query':42s} {'tot':>5s} {'ttft':>6s} {'tps':>5s}  output")
for q in QUERIES:
    dt, ttft, tps, out = call(q)
    print(f"{q[:42]:42s} {dt:5.1f} {ttft or 0:6.2f} {tps or 0:5.0f}  {out}")

print("\n-- no-think variant (FLM ignores this; shown to prove it) --")
dt, ttft, tps, out = call(QUERIES[0], {"chat_template_kwargs": {"enable_thinking": False}})
print(f"nothink {dt:5.1f}s ttft={ttft} tps={tps}  {out}")
