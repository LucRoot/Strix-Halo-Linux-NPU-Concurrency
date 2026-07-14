"""Class-based request routing for tri-surface (NPU/CPU/GPU) serving.

- classifier: advisory-mode NPU request classifier (fail-open)
- dispatcher: advisory/enforcing dispatch with GPU-semaphore overflow gating

See docs/ARCHITECTURE.md for the design and docs/RESULTS.md for why
enforcing mode is gated.
"""

from classifier import (  # noqa: F401
    CLASS_ROUTES,
    append_divergence,
    classify_request,
    would_route_for,
)
from dispatcher import (  # noqa: F401
    ROUTING_TABLE,
    DispatchDecision,
    GpuSemaphoreProtocol,
    StubGpuSemaphore,
    dispatch,
)
