#!/usr/bin/env python3
"""Tests for classifier.py — parsing hardening, coercion, fail-open.

No network: _post is monkeypatched. Run: python3 -m pytest tests/ -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import classifier  # noqa: E402


def _chat_body(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}], "model": "test-model"}


VALID_JSON = json.dumps(
    {
        "query_class": 4,
        "confidence": 0.9,
        "bandwidth_budget_hint": "normal",
        "reasoning": "structured extraction task",
    }
)


class TestStripReasoning:
    def test_strips_think_block(self):
        text = "<think>let me reason about this</think>\n" + VALID_JSON
        assert json.loads(classifier._strip_reasoning(text))["query_class"] == 4

    def test_drops_unterminated_think_tail(self):
        text = VALID_JSON + "\n<think>truncated reasoning that never closes"
        assert json.loads(classifier._strip_reasoning(text))["query_class"] == 4

    def test_strips_code_fences(self):
        text = "```json\n" + VALID_JSON + "\n```"
        assert json.loads(classifier._strip_reasoning(text))["query_class"] == 4


class TestExtractJson:
    def test_first_balanced_object_wins(self):
        data = classifier._extract_first_json_object('prose {"a": 1} trailing {"b": 2}')
        assert data == {"a": 1}

    def test_braces_inside_strings_ignored(self):
        data = classifier._extract_first_json_object('{"reasoning": "use {braces} here"}')
        assert data["reasoning"] == "use {braces} here"

    def test_no_object_raises(self):
        with pytest.raises(ValueError, match="no JSON object"):
            classifier._extract_first_json_object("just prose")

    def test_unterminated_raises(self):
        with pytest.raises(ValueError, match="unterminated"):
            classifier._extract_first_json_object('{"query_class": 4, ')


class TestSalvageTruncated:
    def test_recovers_decision_keys_from_reasoning_cut(self):
        truncated = '{"query_class": 6, "confidence": 0.8, "reasoning": "multi-model delib'
        data = classifier._salvage_truncated(truncated)
        assert data["query_class"] == 6
        assert data["confidence"] == 0.8

    def test_truncation_before_reasoning_raises(self):
        with pytest.raises(ValueError, match="no reasoning key"):
            classifier._salvage_truncated('{"query_class": ')


class TestCoerce:
    def test_valid_payload(self):
        result = classifier._coerce_classification(json.loads(VALID_JSON))
        assert result["ok"] is True
        assert result["query_class"] == 4
        assert result["would_route"] == "cpu"

    def test_class_out_of_range(self):
        with pytest.raises(ValueError, match="out of range"):
            classifier._coerce_classification({"query_class": 9})

    def test_confidence_clamped(self):
        result = classifier._coerce_classification(
            {"query_class": 1, "confidence": 5.0}
        )
        assert result["confidence"] == 1.0

    def test_invalid_hint_defaults_normal(self):
        result = classifier._coerce_classification(
            {"query_class": 1, "bandwidth_budget_hint": "sideways"}
        )
        assert result["bandwidth_budget_hint"] == "normal"


class TestClassifyRequest:
    def test_disabled_returns_none(self, monkeypatch):
        monkeypatch.setattr(classifier, "_ENABLED", False)
        assert classifier.classify_request("anything") is None

    def test_success_path(self, monkeypatch):
        monkeypatch.setattr(classifier, "_ENABLED", True)
        monkeypatch.setattr(
            classifier, "_post", lambda msgs, max_tokens: _chat_body(VALID_JSON)
        )
        result = classifier.classify_request("extract the action items")
        assert result["ok"] is True
        assert result["query_class"] == 4
        assert result["would_route"] == "cpu"
        assert result["salvaged"] is False
        assert result["retried"] is False
        assert "latency_ms" in result

    def test_think_wrapped_payload(self, monkeypatch):
        monkeypatch.setattr(classifier, "_ENABLED", True)
        monkeypatch.setattr(
            classifier,
            "_post",
            lambda msgs, max_tokens: _chat_body(
                "<think>reasoning here</think>" + VALID_JSON
            ),
        )
        result = classifier.classify_request("extract the action items")
        assert result["ok"] is True
        assert result["query_class"] == 4

    def test_retry_on_unparseable_first_response(self, monkeypatch):
        monkeypatch.setattr(classifier, "_ENABLED", True)
        calls = []

        def fake_post(msgs, max_tokens):
            calls.append(max_tokens)
            if len(calls) == 1:
                return _chat_body("<think>reasoning consumed the whole budget")
            return _chat_body(VALID_JSON)

        monkeypatch.setattr(classifier, "_post", fake_post)
        result = classifier.classify_request("extract the action items")
        assert result["ok"] is True
        assert result["retried"] is True
        assert calls[1] == classifier._RETRY_MAX_TOKENS

    def test_fail_open_on_http_error(self, monkeypatch):
        monkeypatch.setattr(classifier, "_ENABLED", True)

        def boom(msgs, max_tokens):
            raise ConnectionError("connection refused")

        monkeypatch.setattr(classifier, "_post", boom)
        result = classifier.classify_request("anything", request_id="req-1")
        assert result["ok"] is False
        assert "ConnectionError" in result["error"]

    def test_fail_open_on_double_parse_failure(self, monkeypatch):
        monkeypatch.setattr(classifier, "_ENABLED", True)
        monkeypatch.setattr(
            classifier, "_post", lambda msgs, max_tokens: _chat_body("no json at all")
        )
        result = classifier.classify_request("anything")
        assert result["ok"] is False


class TestWouldRouteFor:
    def test_all_classes_map(self):
        assert [classifier.would_route_for(c) for c in range(1, 9)] == [
            "cpu", "cpu", "cpu", "cpu", "gpu", "gpu", "npu", "split",
        ]

    def test_unknown_class(self):
        assert classifier.would_route_for(0) is None
        assert classifier.would_route_for(None) is None
        assert classifier.would_route_for("bogus") is None


class TestDivergenceLog:
    def test_append(self, tmp_path):
        target = tmp_path / "state" / "div.jsonl"
        written = classifier.append_divergence({"a": 1}, path=target)
        assert written == target
        assert json.loads(target.read_text().strip()) == {"a": 1}

    def test_append_failure_is_silent(self, tmp_path):
        bad = tmp_path / "nope"  # a file, not a dir -> parent mkdir works but open fails
        bad.write_text("x")
        assert classifier.append_divergence({"a": 1}, path=bad / "sub" / "x.jsonl") is None
