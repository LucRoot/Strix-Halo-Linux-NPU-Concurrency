# Architecture: class-based routing across three execution surfaces

## The pattern

```
                 ┌─────────────────────────────────────────┐
                 │  classifier (1.7B, NPU, always warm)    │
                 │  POST :13305 — OpenAI-compatible         │
                 └──────────────────┬──────────────────────┘
                                    │  {query_class, confidence,
                                    │   bandwidth_budget_hint}
                                    ▼
                 ┌─────────────────────────────────────────┐
                 │  dispatcher (deterministic, fail-open)  │
                 │  advisory mode ──► log + existing path  │
                 │  enforcing mode ─► route by class       │
                 └──┬──────────────┬───────────────┬───────┘
                    ▼              ▼               ▼
              classes 1–4     classes 5–6      class 7 / 8
              CPU 8B tier     iGPU 30B tier    NPU voice / split
```

One small model classifies; a deterministic dispatcher decides; three
silicon surfaces execute. The classifier is a *hint generator*, not a load
balancer: the routing table is static and auditable, and the dispatcher
can ignore the classifier entirely (advisory mode) without losing
anything but telemetry.

## Request classes

The classifier assigns every request exactly one class:

| Class | Description | Default surface |
|---|---|---|
| 1 | Simple factual, lookup | CPU |
| 2 | Code snippet, small edit | CPU |
| 3 | Quick draft, reply | CPU |
| 4 | Analysis, structured extraction | CPU |
| 5 | Complex reasoning, single strong model | iGPU |
| 6 | Multi-model deliberation | iGPU |
| 7 | Voice input | NPU (transcribe → re-route on content) |
| 8 | Batch job | split iGPU + CPU |

Plus one advisory field: `bandwidth_budget_hint` ∈ {`normal`,
`downgrade_to_cpu`}. A borderline 4/5 request carries a downgrade hint so
the dispatcher can keep it off a busy iGPU. The hint is *advisory even in
enforcing mode* — it can only move work away from the GPU, never onto it.

This table is the whole routing policy. It is deliberately boring: a
static dict you can diff, review, and roll back. All the ML uncertainty
lives in the classifier, which cannot hurt you (see modes below).

## Why concurrency is real on Strix Halo

Two models fighting over one memory bus get ~1.3x combined throughput on a
bandwidth-starved platform. Strix Halo's LPDDR5X-8000 gives ~256 GB/s
theoretical / ~158–170 GB/s measured effective — and the tiers are wildly
asymmetric consumers of it:

| Tier | Working set per token | Share of a 30B GPU model's bus pressure |
|---|---|---|
| NPU, 1.7B classifier | ~0.24 GB model, negligible KV | ~1–2% |
| CPU, 8B ternary (Q2) | ~2 GB | ~12% |
| iGPU, 30B Q4 | ~17 GB | 100% |

Zen 5's 64 MB L3 further absorbs the CPU tier's hot layers during decode.
Expected combined throughput for GPU + CPU + NPU concurrent serving:
~1.7–1.9x versus fully sequential. The two CCDs (8 cores each, private L3
each) let you pin CPU inference processes per-CCD with no inter-CCD
contention. These are spec-level expectations; the live-verified
concurrency evidence we have is narrower — the NPU classifier probing
correctly while the iGPU ran at ~87% (docs/RESULTS.md).

## Advisory vs. enforcing modes

The single most important design decision: **the classifier ships in
advisory (shadow) mode and graduates to enforcing only through a gate.**

**Advisory mode** (what runs in production today):

- Every request is pre-classified; the result is attached to the request
  record and appended to a JSONL divergence log, tagged with the
  deterministic route that was actually taken.
- Zero behavior change. The existing deterministic dispatcher routes
  exactly as before.
- Fail-open: any classifier error (down, timeout, unparseable output)
  returns `{"ok": false}` and the request proceeds untouched.
- The divergence log is the tuning instrument: you compare what the
  classifier *would* have done against what the dispatcher *did*, per
  class, until you trust it.

**Enforcing mode** (code exists, gated off):

- Classes 1–4 dispatch to the CPU tier, 5–6 to the iGPU, 7 to the NPU
  voice path, 8 is split.
- Promotion gate: ≥92% accuracy on a held-out 100-sample set covering all
  eight classes, measured on the exact model+surface that will serve
  production. Our 1.7B NPU classifier scored 39.1% exact / 63.0%
  small-vs-big and stays advisory (docs/RESULTS.md). The gate is doing its
  job.

## GPU-semaphore overflow gating

Classes 5–6 default to the iGPU, but one gfx1151 iGPU serving several
30B-class models is a contended resource. In enforcing mode the dispatcher
consults a GPU budget service before honoring a GPU route:

1. Classifier says class 5/6 → request GPU budget from the semaphore.
2. Budget granted → route to iGPU.
3. Budget exhausted, or `bandwidth_budget_hint = downgrade_to_cpu` →
   overflow to the CPU tier (slower, but the request completes).
4. Non-urgent batch class 8 with no GPU budget → defer until the
   semaphore drains.

This makes the CPU/NPU tiers a pressure-release valve rather than a
parallel fast lane: the GPU never queues deeper than its budget, and
interactive classes 1–4 never touch the GPU at all. The dispatcher code
(`router/dispatcher.py`) exposes the semaphore as a small pluggable
interface with a stub implementation so the repo runs standalone.

## Classifier implementation hardening

`router/classifier.py` is the sanitized production module. The parts worth
stealing, all earned against a thinking FLM build:

- **`<think>` stripping** — the FLM build always emits reasoning, so parse
  past it; also handle an unterminated `<think>` (truncated generation).
- **Brace-aware JSON extraction** — scan for the first balanced `{...}`
  rather than regexing; router prose around the JSON is common.
- **Truncated-JSON salvage** — with a flat schema where `reasoning` is the
  last key, a generation cut inside `reasoning` is recovered by dropping
  the tail and closing the object. Decision keys survive; the result is
  flagged `salvaged: true` so you can measure it.
- **"Think briefly" prompt + corrective retry** — the fix that actually
  moved the needle: instruct ≤2 sentences of reasoning in the system
  prompt, and on total parse failure fire one retry with a JSON-only
  framing and a token budget too small to think in. Took the clean-answer
  rate from ~50% to the 80s (docs/RESULTS.md).
- **Fail-open everywhere** — the classifier is telemetry. It must be
  structurally incapable of blocking a request.
