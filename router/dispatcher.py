#!/usr/bin/env python3
"""Reference dispatcher: class-based routing across NPU/CPU/GPU surfaces.

Two modes:

- **advisory** (default, what we run in production): the classifier result
  is logged next to the route the deterministic table would take. Nothing
  changes hands; the divergence log feeds the accuracy gate.
- **enforcing**: classes route to their surfaces per CLASS_ROUTES, with the
  GPU semaphore consulted before honoring a GPU route. Gated behind an
  explicit flag because our 1.7B NPU classifier fails the >92% accuracy
  gate (see docs/RESULTS.md) — do not flip this on without re-gating.

The GPU semaphore is a small pluggable interface (see
``GpuSemaphoreProtocol``) with a stub implementation so this repo runs
standalone. Wire a real GPU budget service before using enforcing mode in
production.

Fail-open: any classifier or semaphore error degrades to the caller's
existing route, never to a blocked request.

Env knobs (all optional):
    DISPATCH_MODE             "advisory" (default) | "enforcing"
    DISPATCH_DEFAULT_ROUTE    route used when the classifier is unavailable
                              or mode is advisory; default "gpu"
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from classifier import (
    CLASS_ROUTES,
    append_divergence,
    classify_request,
    would_route_for,
)

logger = logging.getLogger(__name__)

_MODE = os.environ.get("DISPATCH_MODE", "advisory").strip().lower()
if _MODE not in ("advisory", "enforcing"):
    logger.warning("Unknown DISPATCH_MODE %r, falling back to advisory", _MODE)
    _MODE = "advisory"
_DEFAULT_ROUTE = os.environ.get("DISPATCH_DEFAULT_ROUTE", "gpu").strip().lower()

# Accuracy gate (docs/RESULTS.md): exact-class accuracy must clear this
# before enforcing mode is legitimate. The dispatcher refuses enforcing
# mode unless explicitly overridden, so a config typo cannot silently
# promote an ungated classifier.
_ACCURACY_GATE = 0.92
_ALLOW_UNGATED_ENFORCING = os.environ.get(
    "DISPATCH_ALLOW_UNGATED_ENFORCING", "0"
).strip().lower() in ("1", "true", "yes")


class GpuSemaphoreProtocol(Protocol):
    """Interface the dispatcher needs from a GPU budget service.

    Implement this against your production GPU budget client; the stub below
    keeps this repo runnable standalone.
    """

    def try_acquire(self, amount: int, holder_id: str) -> bool:
        """Attempt to acquire ``amount`` GPU budget units. Non-blocking."""
        ...

    def available_units(self) -> int:
        """Current free GPU budget units; return 0 on any error."""
        ...


class StubGpuSemaphore:
    """Stand-in GPU semaphore: always grants a fixed pool of units.

    NOT for production — it never contends, so enforcing mode would route
    every class 5/6 request to the GPU. Wire the real semaphore client
    before flipping DISPATCH_MODE=enforcing.
    """

    def __init__(self, total_units: int = 100) -> None:
        self._free = total_units

    def try_acquire(self, amount: int, holder_id: str) -> bool:
        if amount <= self._free:
            self._free -= amount
            return True
        return False

    def available_units(self) -> int:
        return self._free


# GPU budget cost per class (units are semaphore-defined; these mirror the
# production lattice: deliberation is heavier than single-model reasoning).
CLASS_GPU_COST = {5: 10, 6: 20, 8: 15}


@dataclass
class DispatchDecision:
    """Outcome of one dispatch call."""

    route: str                      # "cpu" | "gpu" | "npu" | "split"
    mode: str                       # "advisory" | "enforcing"
    query_class: int | None = None
    confidence: float | None = None
    bandwidth_budget_hint: str = "normal"
    reason: str = ""
    classifier_ok: bool = False
    overflowed: bool = False        # GPU route downgraded to CPU by the gate
    classifier_result: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "mode": self.mode,
            "query_class": self.query_class,
            "confidence": self.confidence,
            "bandwidth_budget_hint": self.bandwidth_budget_hint,
            "reason": self.reason,
            "classifier_ok": self.classifier_ok,
            "overflowed": self.overflowed,
        }


def _gate_gpu_route(
    query_class: int,
    hint: str,
    semaphore: GpuSemaphoreProtocol,
    holder_id: str,
) -> tuple[str, bool, str]:
    """Resolve a GPU-bound class against the semaphore.

    Returns (route, overflowed, reason). Overflow always moves work AWAY
    from the GPU (to CPU), never onto it.
    """
    cost = CLASS_GPU_COST.get(query_class, 10)
    if hint == "downgrade_to_cpu":
        return "cpu", True, "bandwidth_budget_hint_downgrade"
    try:
        granted = semaphore.try_acquire(cost, holder_id)
    except Exception as exc:
        logger.warning("GPU semaphore error, overflowing to CPU: %s", exc)
        return "cpu", True, "semaphore_error_cpu_overflow"
    if granted:
        return "gpu", False, "gpu_budget_acquired"
    return "cpu", True, "gpu_exhausted_cpu_overflow"


def dispatch(
    query: str,
    request_type: str = "",
    request_id: str | None = None,
    semaphore: GpuSemaphoreProtocol | None = None,
) -> DispatchDecision:
    """Classify ``query`` and return a routing decision. Never raises.

    Advisory mode: returns DISPATCH_DEFAULT_ROUTE and attaches the
    classification for logging. Enforcing mode: routes by class, with the
    GPU semaphore gating classes 5/6/8.
    """
    holder_id = request_id or f"req-{datetime.now(timezone.utc).timestamp():.3f}"
    result = classify_request(query, request_type, request_id)

    if result is None or not result.get("ok"):
        # Fail-open: classifier disabled or errored -> caller's normal route.
        error = None if result is None else result.get("error")
        decision = DispatchDecision(
            route=_DEFAULT_ROUTE,
            mode=_MODE,
            reason="classifier_unavailable" if result is None else f"classifier_error: {error}",
            classifier_ok=False,
        )
        append_divergence(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "request_id": request_id,
                "request_type": request_type,
                "actual_route": decision.route,
                "classifier": result,
                "divergent": False,
            }
        )
        return decision

    query_class = result["query_class"]
    hint = result["bandwidth_budget_hint"]
    would_route = would_route_for(query_class) or _DEFAULT_ROUTE

    if _MODE == "advisory":
        decision = DispatchDecision(
            route=_DEFAULT_ROUTE,
            mode="advisory",
            query_class=query_class,
            confidence=result.get("confidence"),
            bandwidth_budget_hint=hint,
            reason="advisory_shadow",
            classifier_ok=True,
            classifier_result=result,
        )
        append_divergence(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "request_id": request_id,
                "request_type": request_type,
                "actual_route": decision.route,
                "would_route": would_route,
                "divergent": would_route != decision.route,
                "classifier": result,
            }
        )
        return decision

    # Enforcing mode. Refuse unless the operator has explicitly accepted an
    # ungated classifier — the accuracy gate is a process, not a setting.
    if not _ALLOW_UNGATED_ENFORCING:
        logger.error(
            "DISPATCH_MODE=enforcing requires DISPATCH_ALLOW_UNGATED_ENFORCING=1 "
            "after passing the >%.0f%% accuracy gate; falling back to advisory",
            _ACCURACY_GATE * 100,
        )
        decision = DispatchDecision(
            route=_DEFAULT_ROUTE,
            mode="advisory",
            query_class=query_class,
            confidence=result.get("confidence"),
            bandwidth_budget_hint=hint,
            reason="enforcing_blocked_ungated_classifier",
            classifier_ok=True,
            classifier_result=result,
        )
        return decision

    semaphore = semaphore or StubGpuSemaphore()
    overflowed = False
    if would_route in ("gpu", "split") and query_class in CLASS_GPU_COST:
        route, overflowed, reason = _gate_gpu_route(
            query_class, hint, semaphore, holder_id
        )
        if would_route == "split" and route == "gpu":
            route = "split"  # batch kept its split once GPU budget was granted
    elif would_route == "gpu" and hint == "downgrade_to_cpu":
        route, overflowed, reason = "cpu", True, "bandwidth_budget_hint_downgrade"
    else:
        route, reason = would_route, "class_route"

    decision = DispatchDecision(
        route=route,
        mode="enforcing",
        query_class=query_class,
        confidence=result.get("confidence"),
        bandwidth_budget_hint=hint,
        reason=reason,
        classifier_ok=True,
        overflowed=overflowed,
        classifier_result=result,
    )
    append_divergence(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "request_type": request_type,
            "actual_route": decision.route,
            "would_route": would_route,
            "divergent": overflowed,
            "classifier": result,
        }
    )
    return decision


# Static route table re-export for callers that want the policy without a
# classifier call (e.g. health dashboards).
ROUTING_TABLE = dict(CLASS_ROUTES)
