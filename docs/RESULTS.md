# Results: what the NPU tier actually delivered

All numbers measured on a Ryzen AI MAX+ 395 box (128 GB LPDDR5X-8000,
ROCm 7.2.2, FLM v0.9.45 on XDNA 2) between 2026-07-11 and 2026-07-12.

## What's live

**NPU inference works, cheaply and concurrently.** A 1.7B-class `-NPU2`
model via Lemonade/FLM on `127.0.0.1:13305`:

| Metric | Value | Verified |
|---|---|---|
| Decode throughput | 36–39 tok/s | 2026-07-11 probe |
| TTFT | ~0.8 s | 2026-07-11 probe |
| FLM child RSS | ~4.8 GB (under 6G cgroup cap) | 2026-07-11 |
| iGPU/CPU cost | ~zero — probes passed while iGPU at ~87% | 2026-07-11, 6/6 queries |
| Smoke classification | 6/6 probe queries correct | 2026-07-11 |

**Shadow-mode router runs in production.** Every production fire is
pre-classified by the NPU router, advisory-only, fail-open. Over 93 fires
(2026-07-11 → 2026-07-12):

| Stat | Value |
|---|---|
| Clean classifications (`ok=true`) | 77 / 93 = **82.8%** |
| Classes observed live | 1 (36), 6 (35), 4 (4), 2 (1), 5 (1) — 3/7/8 never seen |
| Median classify latency (ok) | 9.4 s |
| Failure breakdown | unparseable output 9, lemond unreachable 5, timeout 2 |

An earlier same-day snapshot read ~84% ok; the rate drifts with lemond
uptime and box load. ~9.4 s median latency is fine for an async shadow
classifier running alongside the request; it would be heavy inline in an
enforcing path, and is another reason enforcing needs a faster or
cache-fronted classifier.

## The accuracy gate: failed, conclusively

Before any authoritative routing, the spec requires >92% classification
accuracy on a 100-sample held-out set (8 classes). We ran the gate against
the NPU-hosted 1.7B router (`n1_accuracy_npu_20260711.json`):

| Metric | Result | Gate |
|---|---|---|
| Exact-class accuracy | **39.1%** | >92% — FAIL |
| Small (1–4) vs big (5–8) split | **63.0%** | — |
| Latency p50 / p95 | 7.8 s / 12.6 s | — |

The run stopped at 46/100 samples because the result was already
conclusive. The error shape is **one-directional under-assignment**:

- Prompts expected to route small routed small **24/24 (100%)**.
- Prompts expected to route big routed big only **5/22 (23%)**.
- Expected class 7 (voice) → class 1 in all 7 cases. Expected class 8
  (batch) → class 1 in 4 of 6.

One asymmetry worth noting: when the model *does* say "big", it's right —
5/5 big verdicts were correct (100% precision). It is conservative, not
random. But no one-sided exploitation is safe: trusting "small" verdicts
would misroute ~41% of genuinely big work onto the small tier.

**Verdict: authoritative routing on the 1.7B NPU classifier is not
approved.** It remains shadow-only. Per the spec's own fallback, the next
run hosts the same router prompt on an 8B CPU model and re-gates.

## The big lesson: the NPU is structurally idle

After all of this, the honest tally of NPU utilization on a 7-model fleet:

- The only request class that *structurally* reaches the NPU in the
  deterministic dispatcher is class 7 (voice) — and the NPU voice pipeline
  itself is blocked upstream (`whispercpp:npu` is Windows-only), so even
  that runs elsewhere today.
- The classifier living on the NPU is advisory telemetry; it influences
  nothing yet.
- Everything else the spec wanted on the NPU (multiple always-warm small
  models, TTS) is blocked by the FLM fixed-zoo constraint.

So: **the XDNA NPU on Linux is today a one-model device, and that model is
a classifier that isn't accurate enough to use.** The hardware works,
the driver works, the concurrency is real — the ecosystem gap (no local
compile path, Windows-only recipes) is what strands it. If you are
planning a Strix Halo build around heavy NPU utilization, plan for the
zoo, not for your own models.

## What we'd change

1. **Skip the 1.7B router; gate on an 8B classifier from day one.** The
   shadow-mode infrastructure (advisory wiring, divergence log, fail-open)
   is model-agnostic — the gate would have told us the same thing about
   the 8B in one afternoon instead of after a full integration.
2. **Budget for the thinking model explicitly.** FLM ignores no-think;
   every token budget must cover reasoning + answer, and every consumer
   needs the strip/salvage/retry machinery in `router/classifier.py`.
   Assume ~2x the tokens you'd use with a non-thinking small model.
3. **Treat lemond as a real service, not a sidecar.** 5 of 93 shadow
   failures were `Connection refused` — lemond restarts under box churn.
   Health-check it like any other inference backend; our unit's
   `Restart=on-failure` recovered it, but the router saw the gap.
4. **Keep the accuracy gate non-negotiable.** It is the only thing between
   "the router said so" and silent quality regression on 41% of your hard
   requests. Advisory-first cost us nothing and told us everything.
5. **Don't plan product features on NPU model diversity until the Linux
   compile path exists.** One always-warm small model is the realistic
   envelope today.
