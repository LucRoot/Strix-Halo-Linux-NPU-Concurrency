# NPU setup: Lemonade + FastFlowLM on the XDNA 2 NPU (Linux)

Everything here was done on a Ryzen AI MAX+ 395 (gfx1151 APU, XDNA 2 NPU)
running Linux kernel 6.x with the amdxdna driver, verified 2026-07-11.
Steps not re-run since the original bring-up are marked
`[unverified — from build notes]`.

## 0. Prerequisites

```bash
# The NPU shows up as an accel device owned by group render:
ls -l /dev/accel/accel0
# crw-rw---- 1 root render ... /dev/accel/accel0

# Your serving user must be in the render group:
sudo usermod -aG render llm
```

You need AMD's amdxdna kernel driver and XRT userspace. FastFlowLM's
portable tarball (below) bundles its own XRT libs, which is what we use —
no system XRT install required.

## 1. Install Lemonade Server

```bash
pipx install lemonade-server    # or: pip install lemonade-server in a venv
which lemond                    # e.g. /home/<npu-user>/.local/bin/lemond
```

[unverified — from build notes: pipx path; we installed into a dedicated
serving user's environment]

Upstream docs: <https://lemonade-server.ai/docs> — the concurrency
architecture in this repo is our delta on top of stock Lemonade; the
install itself is standard.

## 2. Install FastFlowLM (FLM) — the actual NPU runtime

**This is the load-bearing discovery:** on Linux, Lemonade's NPU recipes
that go through `ryzenai-llm` are **Windows-only**. The only Linux NPU
inference path we found is FLM (FastFlowLM), and on Linux Lemonade locates
the FLM binary **by searching `PATH`** (its auto-install is Windows-only).
So you must lay FLM down yourself and put it on PATH.

```bash
mkdir -p ~/.cache/lemonade/bin
cd /tmp
curl -sL -o flm.tar.gz \
  "https://github.com/FastFlowLM/FastFlowLM/releases/download/v0.9.45/fastflowlm_0.9.45_linux.tar.gz"
tar xzf flm.tar.gz -C ~/.cache/lemonade/bin/
ls ~/.cache/lemonade/bin
# flm  flm-real  lib/  model_list.json  xclbins/
```

Layout notes:

- `flm` is a ~1 KB wrapper script that sets `XILINX_XRT` /
  `LD_LIBRARY_PATH` to the bundled `lib/` and then `exec`s `flm-real`.
- `flm-real` is the actual 110 MB inference binary. Remember this name —
  it matters for the orphan lesson below.
- `model_list.json` is the precompiled model zoo manifest; `xclbins/`
  holds the per-model NPU kernel binaries.

```bash
export PATH="$HOME/.cache/lemonade/bin:$PATH"
flm validate
# Expect: NPU detected (8-column), firmware 1.1.2.65, amdxdna 0.7 — green
```

[unverified — from build notes: exact `flm validate` output fields]

## 3. Pull and register a model

**Hard constraint:** FLM runs only its own precompiled `-NPU2` model zoo.
You cannot compile an arbitrary checkpoint for the XDNA NPU locally — the
vendor has to publish an `-NPU2` build. Pick a model from the zoo
(`model_list.json`). We run `<your-npu2-model>-NPU2` (1.6 GB) as the router
model:

```bash
flm pull <your-npu2-model>
# lands in ~/.config/flm/models (~1.6 GB)
```

Register it with Lemonade as a user recipe so lemond serves it:

```bash
lemonade-server add user.<your-npu2-model> \
  --recipe flm --checkpoint <your-npu2-model>-NPU2
```

[unverified — from build notes: exact `add` subcommand flags; check
`lemonade-server --help` on your version]

## 4. Run lemond under systemd — the two non-obvious blockers

Running `lemond` interactively works. Running it under systemd fails twice
for reasons that are not in the upstream docs:

1. **Locked memory.** amdxdna needs large mlocked buffers for XRT; the
   default 8 MB `ulimit -l` is too low. Fix: `LimitMEMLOCK=infinity`.
2. **Runtime directory.** lemond requires a writable
   `XDG_RUNTIME_DIR`/`RUNTIME_DIRECTORY`. Under systemd that means
   declaring `RuntimeDirectory=`.

A third subtlety: the unit's `PATH` must include the FLM bin dir from
step 2, or lemond cannot find `flm`.

The full unit (also in `config/lemonade-npu.service`):

```ini
[Unit]
Description=Lemonade NPU Server (lemond, FastFlowLM/XDNA2 NPU tier)
Documentation=https://lemonade-server.ai/docs
After=network.target
StartLimitIntervalSec=300
StartLimitBurst=5

[Service]
Type=simple
User=<npu-user>
Group=<npu-user>
Environment=HOME=/home/<npu-user>
Environment=LEMONADE_CACHE_DIR=/home/<npu-user>/.cache/lemonade
# On Linux, Lemonade locates FLM (FastFlowLM) by searching PATH.
Environment=PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/home/<npu-user>/.cache/lemonade/bin
# lemond requires a writable runtime dir; systemd provides it via RUNTIME_DIRECTORY.
RuntimeDirectory=lemonade-npu
RuntimeDirectoryMode=0755
ExecStart=/usr/bin/lemond --port 13305 --host localhost /home/<npu-user>/.cache/lemonade
Restart=on-failure
RestartSec=5
# NPU (amdxdna) requires large locked-memory for XRT buffers; default 8MB is too low.
LimitMEMLOCK=infinity
# NPU device access (/dev/accel/accel0 is group render)
SupplementaryGroups=render
# Resource guards: keep the NPU tier from starving the rest of the box.
Nice=10
CPUWeight=50
MemoryMax=6G

[Install]
WantedBy=multi-user.target
```

```bash
sudo cp config/lemonade-npu.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now lemonade-npu.service
systemctl is-active lemonade-npu.service          # active
cat /proc/$(pgrep -x lemond)/limits | grep -i locked   # Max locked memory: unlimited
```

The `MemoryMax=6G` cap is deliberate: the FLM child holds ~4.8 GB RSS with
one 1.7B model loaded, and on a unified-memory APU every gigabyte is
shared with the GPU tier. `Nice=10`/`CPUWeight=50` keep lemond's
( modest) CPU usage behind the CPU inference tier.

## 5. Verify inference on the NPU

```bash
curl -s http://127.0.0.1:13305/api/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "user.<your-npu2-model>",
    "messages": [{"role":"user","content":"Name three prime numbers."}],
    "temperature": 0.1, "max_tokens": 64
  }' | python3 -m json.tool
```

Measured on this box (2026-07-11): **36–39 tok/s decode, ~0.8 s TTFT**,
while the iGPU simultaneously ran at ~87% utilization — 6/6 classification
probe queries answered correctly with `device: npu`, proving the surfaces
don't interfere. `scripts/npu_probe.py` reproduces the probe.

## Pitfalls (all earned)

- **`ryzenai-llm` is Windows-only on Linux Lemonade.** If a recipe
  silently falls back to CPU, this is why. Use FLM.
- **The FLM zoo is fixed.** "Run my own fine-tune on the NPU" is not
  possible until the vendor ships an `-NPU2` build of your architecture.
  We wanted a ternary 1.7B on the NPU; it doesn't exist in the zoo, so the
  closest zoo model (<your-npu2-model>-NPU2) fills the router role.
- **`whispercpp:npu` is also Windows-only.** The NPU voice pipeline
  (Whisper STT + TTS) in our concurrency spec is not shippable on Linux
  today. The NPU's realistic workload on Linux is small LLMs only.
- **The FLM build always thinks.** FLM v0.9.45 emits `<think>` reasoning
  on every request and ignores the no-think kwarg. Any structured-output
  consumer (like our classifier) must budget tokens for reasoning +
  answer, and strip/salvage `<think>` blocks. See
  `router/classifier.py` — getting this wrong cost us a 50% parse-failure
  rate before the hardening described in docs/RESULTS.md.
- **The `flm-real` orphan.** During manual bring-up — before lemond owned
  the process tree — we restarted lemond while its child `flm-real`
  survived. The orphan kept holding the Lemonade port *and* the NPU
  device (~4.8 GB RSS), and every subsequent lemond start failed on bind.
  Recovery:

  ```bash
  pgrep -af flm-real          # find it
  kill <pid>                  # then start the service
  ```

  Under the systemd unit above, default cgroup kill semantics take the
  children down with lemond, so this only bites when you start things by
  hand. Rule: before any manual Lemonade restart, check for a stray
  `flm-real`.

## Where this fits

The NPU tier is the "small/fast class" surface of the tri-processor
architecture in [ARCHITECTURE.md](ARCHITECTURE.md): it hosts the always-warm
request classifier and nothing else (today). The spec's larger ambition —
multiple small models time-sliced on the NPU — is blocked by the FLM zoo
constraint above, and is documented as aspirational in the README.
