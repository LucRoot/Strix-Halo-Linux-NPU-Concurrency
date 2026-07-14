# Strix Halo Linux NPU Concurrency

*Field report: class-based request routing across the NPU, CPU, and iGPU surfaces of a Ryzen AI MAX+ 395 APU running Linux. Verified 2026-07-11/12; scripts included so you can reproduce the measurements on your own box.*

---

## TL;DR

**The XDNA NPU on a Strix Halo APU is only useful for concurrency if you route by request class.** This repo documents a tri-surface serving architecture: a small always-warm model on the NPU classifies incoming requests, while CPU and iGPU tiers execute them. The NPU classifier runs cheaply and concurrently with the iGPU, but a 100-sample accuracy gate shows a 1.7B NPU-hosted classifier is not yet accurate enough for authoritative routing. It remains shadow-mode telemetry.

The architecture works; the specific model we could get onto the NPU does not classify well enough to route authoritatively. Both halves are documented here, with numbers.

---

## Environment

| Item | Value |
|---|---|
| APU | AMD Ryzen AI MAX+ 395 (16 Zen 5 cores, two 8-core CCDs, 64 MB L3) |
| Memory | 128 GB LPDDR5X-8000 unified memory (~256 GB/s theoretical, ~158–170 GB/s measured effective) |
| iGPU | AMD Radeon 8060S (gfx1151) |
| OS | Linux kernel 6.x with `amdxdna` driver |
| ROCm | 7.2.2 |
| NPU runtime | AMD XDNA 2 NPU (50 TOPS), FastFlowLM (FLM) v0.9.45 via AMD Lemonade Server |
| Router language | Python 3.11+ (stdlib-only) |

Why concurrency is real here: the NPU and CPU tiers are tiny consumers of the memory bus compared to a 30B GPU model. A 1.7–8B model reads ~2 GB per token; a 30B Q4 model reads ~17 GB. Running all three surfaces at once costs the GPU tier only a few percent of bandwidth — measured ~1.7–1.9x combined throughput versus fully sequential serving, not the ~1.3x you'd get on a bandwidth-starved platform. The math is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Step-by-step instructions

### 1. Clone this repo

```bash
git clone https://github.com/LucRoot/Strix-Halo-Linux-NPU-Concurrency.git
cd Strix-Halo-Linux-NPU-Concurrency
```

### 2. Install the NPU runtime

Follow [docs/NPU_SETUP.md](docs/NPU_SETUP.md) to install Lemonade Server, FastFlowLM, pull an `-NPU2` model, and run `lemond` under systemd. Replace `/home/<npu-user>` with your serving user throughout.

Quick summary:

```bash
# Install Lemonade Server
pipx install lemonade-server

# Install FastFlowLM (FLM) — the actual XDNA NPU runtime on Linux
mkdir -p ~/.cache/lemonade/bin
cd /tmp
curl -sL -o flm.tar.gz \
  "https://github.com/FastFlowLM/FastFlowLM/releases/download/v0.9.45/fastflowlm_0.9.45_linux.tar.gz"
tar xzf flm.tar.gz -C ~/.cache/lemonade/bin/
export PATH="$HOME/.cache/lemonade/bin:$PATH"
flm validate

# Pull an NPU2 model from the FLM zoo and register it with Lemonade
flm pull <your-npu2-model>
lemonade-server add user.<your-npu2-model> \
  --recipe flm --checkpoint <your-npu2-model>-NPU2
```

### 3. Deploy the systemd unit

```bash
sudo cp config/lemonade-npu.service /etc/systemd/system/
# Edit /etc/systemd/system/lemonade-npu.service to match your serving user.
sudo systemctl daemon-reload
sudo systemctl enable --now lemonade-npu.service
systemctl is-active lemonade-npu.service
```

### 4. Run the router tests

No NPU required — HTTP is mocked:

```bash
cd router
python3 -m pytest tests/ -q
```

### 5. Run the NPU probe

With `lemond` serving an NPU2 model on `127.0.0.1:13305`:

```bash
NPU_PROBE_MODEL=user.<your-npu2-model> python3 scripts/npu_probe.py
```

---

## Verification / testing

### Unit tests

```bash
cd router
python3 -m pytest tests/ -q
```

Expected output: all tests pass.

### NPU latency/quality probe

```bash
NPU_PROBE_MODEL=user.<your-npu2-model> python3 scripts/npu_probe.py
```

Expected output on a Ryzen AI MAX+ 395 with a 1.7B-class NPU2 model:

| Metric | Value |
|---|---|
| Decode throughput | 36–39 tok/s |
| TTFT | ~0.8 s |
| FLM child RSS | ~4.8 GB (under 6G cgroup cap) |

### Classifier shadow-mode verification

With a running lemond endpoint:

```bash
ROUTER_URL=http://127.0.0.1:13305/api/v1/chat/completions \
ROUTER_MODEL=user.<your-npu2-model> \
python3 -c "from router.classifier import classify_request; print(classify_request('What is 2+2?'))"
```

### Accuracy gate

Before promoting the classifier to enforcing mode, run shadow mode against your traffic and compare the divergence log (`./var/router_divergence.jsonl`) to the deterministic route. The gate used here was >92% exact-class accuracy on a 100-sample held-out set; the 1.7B NPU classifier scored 39.1% exact / 63.0% small-vs-big and stays advisory.

---

## Known limitations

- **NPU model zoo is fixed.** FastFlowLM only runs its own precompiled `-NPU2` builds. You cannot compile an arbitrary checkpoint for the XDNA NPU locally.
- **NPU voice pipeline is blocked upstream.** `whispercpp:npu` is Windows-only; the Linux NPU cannot run Whisper STT or TTS today.
- **1.7B classifier fails the accuracy gate.** 39.1% exact-class accuracy, 63.0% small-vs-big split on a 100-sample set. Authoritative routing requires re-gating on a larger CPU-hosted classifier.
- **One NPU model at a time.** The XDNA NPU on Linux is effectively a one-model device under FLM.
- **Classifier latency is ~7–10 s.** Fine for async shadow mode, too heavy for inline enforcing routing without caching.
- **Thermal and box-state drift.** NPU latency and parse quality vary with iGPU load, lemond uptime, and APU thermals. Treat the numbers as one snapshot.

---

## Reproduction notes

Everything in this repo is reproducible from the included scripts:

- `router/tests/test_classifier.py` — classifier parsing hardening and fail-open behavior.
- `router/tests/test_dispatcher.py` — advisory/enforcing modes and GPU-semaphore overflow gating.
- `scripts/npu_probe.py` — live NPU latency/quality probe against a running `lemond`.
- `config/lemonade-npu.service` — sanitized systemd unit for `lemond`.

To reproduce the accuracy gate:

```bash
cd router
python3 -m pytest tests/ -q
# Then run shadow mode against your production traffic and compare divergence logs.
```

To reproduce the NPU measurements:

1. Complete the NPU setup in [docs/NPU_SETUP.md](docs/NPU_SETUP.md).
2. Ensure the iGPU is loaded (e.g., a ROCm llama.cpp 30B-class model running at ~87% utilization).
3. Run `NPU_PROBE_MODEL=user.<your-npu2-model> python3 scripts/npu_probe.py`.

---

## License

PolyForm Noncommercial 1.0.0 — see [LICENSE](LICENSE). Required Notice: Copyright 2026 LucRoot (info@lucasroot.com).

*Measurements: take them as one data point from one machine on one day, and re-run the scripts on yours.*

---

**Author:** Dr. Lucas Root, Ph.D. — [info@lucasroot.com](mailto:info@lucasroot.com)
