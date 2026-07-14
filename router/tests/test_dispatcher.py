#!/usr/bin/env python3
"""Tests for dispatcher.py — advisory/enforcing modes, GPU overflow gating.

No network: classify_request is monkeypatched. Run: python3 -m pytest tests/ -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import classifier  # noqa: E402
import dispatcher  # noqa: E402


def _ok(query_class: int, hint: str = "normal", confidence: float = 0.9) -> dict:
    return {
        "ok": True,
        "query_class": query_class,
        "confidence": confidence,
        "bandwidth_budget_hint": hint,
        "reasoning": "test",
        "would_route": classifier.CLASS_ROUTES[query_class],
        "latency_ms": 10.0,
    }


@pytest.fixture(autouse=True)
def _silence_divergence_log(monkeypatch):
    monkeypatch.setattr(dispatcher, "append_divergence", lambda entry: None)


@pytest.fixture
def advisory(monkeypatch):
    monkeypatch.setattr(dispatcher, "_MODE", "advisory")


@pytest.fixture
def enforcing(monkeypatch):
    monkeypatch.setattr(dispatcher, "_MODE", "enforcing")
    monkeypatch.setattr(dispatcher, "_ALLOW_UNGATED_ENFORCING", True)


class TestAdvisoryMode:
    def test_default_route_returned_with_classification(self, advisory, monkeypatch):
        monkeypatch.setattr(dispatcher, "classify_request", lambda *a, **k: _ok(1))
        decision = dispatcher.dispatch("what is 2+2")
        assert decision.mode == "advisory"
        assert decision.route == dispatcher._DEFAULT_ROUTE  # unchanged by classifier
        assert decision.query_class == 1
        assert decision.classifier_ok is True

    def test_classifier_error_fails_open(self, advisory, monkeypatch):
        monkeypatch.setattr(
            dispatcher,
            "classify_request",
            lambda *a, **k: {"ok": False, "error": "ConnectionError: refused"},
        )
        decision = dispatcher.dispatch("anything")
        assert decision.route == dispatcher._DEFAULT_ROUTE
        assert decision.classifier_ok is False
        assert "classifier_error" in decision.reason

    def test_classifier_disabled_fails_open(self, advisory, monkeypatch):
        monkeypatch.setattr(dispatcher, "classify_request", lambda *a, **k: None)
        decision = dispatcher.dispatch("anything")
        assert decision.route == dispatcher._DEFAULT_ROUTE
        assert decision.classifier_ok is False


class TestEnforcingGate:
    def test_enforcing_refused_without_explicit_ungated_flag(self, monkeypatch):
        monkeypatch.setattr(dispatcher, "_MODE", "enforcing")
        monkeypatch.setattr(dispatcher, "_ALLOW_UNGATED_ENFORCING", False)
        monkeypatch.setattr(dispatcher, "classify_request", lambda *a, **k: _ok(1))
        decision = dispatcher.dispatch("what is 2+2")
        assert decision.mode == "advisory"  # fell back
        assert decision.reason == "enforcing_blocked_ungated_classifier"


class TestEnforcingMode:
    def test_cpu_classes_route_cpu(self, enforcing, monkeypatch):
        for cls in (1, 2, 3, 4):
            monkeypatch.setattr(
                dispatcher, "classify_request", lambda *a, _c=cls, **k: _ok(_c)
            )
            assert dispatcher.dispatch("q").route == "cpu"

    def test_gpu_class_with_budget_routes_gpu(self, enforcing, monkeypatch):
        monkeypatch.setattr(dispatcher, "classify_request", lambda *a, **k: _ok(6))
        decision = dispatcher.dispatch("deliberate", semaphore=dispatcher.StubGpuSemaphore())
        assert decision.route == "gpu"
        assert decision.overflowed is False

    def test_gpu_class_without_budget_overflows_cpu(self, enforcing, monkeypatch):
        monkeypatch.setattr(dispatcher, "classify_request", lambda *a, **k: _ok(6))
        decision = dispatcher.dispatch(
            "deliberate", semaphore=dispatcher.StubGpuSemaphore(total_units=0)
        )
        assert decision.route == "cpu"
        assert decision.overflowed is True
        assert decision.reason == "gpu_exhausted_cpu_overflow"

    def test_downgrade_hint_moves_off_gpu(self, enforcing, monkeypatch):
        monkeypatch.setattr(
            dispatcher,
            "classify_request",
            lambda *a, **k: _ok(5, hint="downgrade_to_cpu"),
        )
        decision = dispatcher.dispatch("reason", semaphore=dispatcher.StubGpuSemaphore())
        assert decision.route == "cpu"
        assert decision.overflowed is True
        assert decision.reason == "bandwidth_budget_hint_downgrade"

    def test_hint_never_moves_onto_gpu(self, enforcing, monkeypatch):
        # A CPU class with a normal hint must stay on CPU.
        monkeypatch.setattr(dispatcher, "classify_request", lambda *a, **k: _ok(2))
        decision = dispatcher.dispatch("small edit", semaphore=dispatcher.StubGpuSemaphore())
        assert decision.route == "cpu"
        assert decision.overflowed is False

    def test_batch_split_with_budget(self, enforcing, monkeypatch):
        monkeypatch.setattr(dispatcher, "classify_request", lambda *a, **k: _ok(8))
        decision = dispatcher.dispatch("nightly batch", semaphore=dispatcher.StubGpuSemaphore())
        assert decision.route == "split"

    def test_batch_split_without_budget_overflows(self, enforcing, monkeypatch):
        monkeypatch.setattr(dispatcher, "classify_request", lambda *a, **k: _ok(8))
        decision = dispatcher.dispatch(
            "nightly batch", semaphore=dispatcher.StubGpuSemaphore(total_units=0)
        )
        assert decision.route == "cpu"
        assert decision.overflowed is True

    def test_voice_class_routes_npu(self, enforcing, monkeypatch):
        monkeypatch.setattr(dispatcher, "classify_request", lambda *a, **k: _ok(7))
        assert dispatcher.dispatch("[audio]").route == "npu"

    def test_semaphore_error_overflows_safely(self, enforcing, monkeypatch):
        class BrokenSemaphore:
            def try_acquire(self, amount, holder_id):
                raise RuntimeError("semaphore service down")

            def available_units(self):
                return 0

        monkeypatch.setattr(dispatcher, "classify_request", lambda *a, **k: _ok(5))
        decision = dispatcher.dispatch("reason", semaphore=BrokenSemaphore())
        assert decision.route == "cpu"
        assert decision.overflowed is True
        assert decision.reason == "semaphore_error_cpu_overflow"
