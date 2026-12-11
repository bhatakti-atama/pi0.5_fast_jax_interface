# Project log

The project's working README until 2026-12-11, kept as written: the phase-by-phase status, each phase's
results as they came in, and the setup for every environment (stock openpi, the Pallas lab, the engine).
The [README](../README.md) is now the landing page. The latest numbers are there and in
[phase3-results.md](phase3-results.md).

---

An open-source, low-latency inference engine for Physical Intelligence's π0.5
vision-language-action model (the JAX version in
[openpi](https://github.com/Physical-Intelligence/openpi)), targeting Google
Cloud TPUs at batch size 1: one robot sends one observation and gets one
action chunk back as fast and as consistently as possible.

## Status

| Phase | What | State |
|---|---|---|
| 1. Baseline | Measure, profile and record stock openpi π0.5 on an RTX 3080 and a TPU v5e | **done** (2026-12-05) |
| 2. Pallas lab | Practice kernels: tiled elementwise and tiled matmul (quantized matmul deferred) | **done** (2026-12-07) |
| 3. Engine | Our own π0.5 inference engine; target ≤ 30 ms p50 on a v5e-1 | in progress: E0 (2026-12-07), E2 (2026-12-08) and E3 (2026-12-10) done; E1 folded into E2; libero at 30.5 ms |

Phase 1 results (`pi05_libero`, device time, typical (p50) / worst 1 in 100 (p99)):

| | RTX 3080 | TPU v5e | Ideal on v5e |
|---|---|---|---|
| Whole inference | 161.4 / 168.3 ms | 52.7 / 53.1 ms | ~31 ms |
| Images + prompt (prefix) | 120.6 ms | 36.7 ms | ~23 ms |
| 10 denoising steps | 40.8 ms | 16.0 ms | ~7.8 ms |

Details, profiles and the gaps Phase 3 should attack: [docs/phase1-baseline.md](phase1-baseline.md).

Phase 2 results (our Pallas kernels vs. XLA, best block per device):

| | RTX 3080 | TPU v5e |
|---|---|---|
| Lab 1: elementwise, memory-bound | 77% of peak bandwidth (XLA 72%) | 51% (XLA 50%); mostly a ~0.19 ms fixed per-call cost |
| Lab 2: prefix matmul, compute-bound | 91% of XLA's speed | 88% of XLA's speed |
| Lab 2: suffix matmul, memory-bound | 99% of XLA's speed | 112% of XLA's speed |

The TPU streams extra bytes at an estimated ~700 GB/s (85% of peak), while openpi's denoising step reaches
~390 GB/s, so the suffix very likely has room to gain without quantization. (The 3080 used here turned out
to have faulty VRAM; its timings passed output checks, but correctness rests on the TPU.) Details: [docs/phase2-lab.md](phase2-lab.md).

Phase 3 results so far (TPU v5e, device time p50 / p99; parity = worst rel_l2 vs. the noise floor):

| Step | `pi05_libero` | `pi05_droid` | Parity (libero / droid) |
|---|---|---|---|
| openpi baseline (JAX 0.5.3) | 52.7 / 53.1 ms | 52.4 / 52.8 ms | reference |
| E0 parity engine (JAX 0.12.1) | 43.2 / 43.4 ms | 43.2 / 43.4 ms | 48% / 63% of floor: pass |
| E2 skip config-absent camera slots + batched SigLIP | 34.2 / 34.7 ms | 34.2 / 34.5 ms | 53% / 60% of floor: pass |
| E3 prompt length buckets (32/64/128/200) | **30.5 / 30.9 ms** | **31.2 / 32.0 ms** | 45% / 53% of floor: pass |

E0 does the same math as openpi; the 9.5 ms gap most likely comes from the newer compiler, not E0's code.
E1 was folded into E2 after a trace showed the newer compiler had already removed its main target. E2 cuts
21% by not computing the camera slot both configs leave empty, and by encoding the cameras in one batch.
E3 cuts another 9–11% by running each prompt at the shortest of 4 precompiled lengths instead of always
200 tokens. libero is now 0.5 ms above the 30 ms target; the denoising steps' memory bandwidth is next.
Details: [docs/phase3-results.md](phase3-results.md). Study guide for everything so far:
[docs/study-notes.md](study-notes.md).

## Docs

| Doc | What it's for |
|---|---|
| [docs/primer.md](primer.md) | Start here: the model, the hardware, the tools, a glossary |
| [docs/study-notes.md](study-notes.md) | Study guide: everything built and measured so far, step by step, with self-check questions |
| [docs/phase1-baseline.md](phase1-baseline.md) | Phase 1 results: latency, traces, noise floor, the 3 largest gaps |
| [docs/phase2-lab.md](phase2-lab.md) | Phase 2 results: Pallas kernels on the 3080 and v5e, and what they mean for Phase 3 |
| [docs/phase3-results.md](phase3-results.md) | Phase 3 results: each engine step's latency and parity vs. openpi and the ideal |
| [Design spec](superpowers/specs/2026-12-04-pi05-tpu-inference-engine-design.md) | Goals, bottlenecks (B1–B8), phases, Phase 3 roadmap (E0–E8) |
| [Phase 1 plan](superpowers/plans/2026-12-04-phase1-baseline.md) | The task-by-task plan, plus as-built notes |
| [Phase 2 plan](superpowers/plans/2026-12-06-phase2-pallas-lab.md) | The task-by-task plan, plus as-built notes |
| [Phase 3 / E0 plan](superpowers/plans/2026-12-07-phase3-e0-parity-engine.md) | The task-by-task plan, plus as-built notes |
| [Phase 3 / E2 plan](superpowers/plans/2026-12-07-phase3-e2-skip-absent-slots.md) | The task-by-task plan, plus as-built notes |
| [Phase 3 / E3 plan](superpowers/plans/2026-12-08-phase3-e3-prompt-buckets.md) | The task-by-task plan, plus as-built notes |
| [docs/colab-tpu-runbook.md](colab-tpu-runbook.md) | Copy-paste Colab cells to rerun Phase 1, Phase 2 or Phase 3 (E0, E2, E3) on a TPU |

## Setup (Phase 1: stock openpi)

```bash
git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi third_party/openpi
git -C third_party/openpi checkout 215abfb217dbac7d5f1273282331b9b1866c0479
git -C third_party/openpi submodule update --init --recursive
cd third_party/openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e . && cd -

# check it works
uv run --project third_party/openpi pytest reference/tests/test_env.py -v
```

## Setup (Phase 2: Pallas lab)

The lab has its own environment on current JAX (0.12.1), separate from openpi's.

```bash
uv sync --project lab --extra cuda12
cd lab && uv run pytest -v               # CPU only by default: interpret-mode tests + TPU compile checks
uv run python -m tools.precheck_tpu      # compiles every TPU sweep config for a TPU, before a Colab run
```

**Where things run:** correctness and compile checks run locally on the CPU (no GPU, no TPU needed:
JAX can compile TPU kernels for a TPU without one). Real-TPU correctness and all timing run on Colab.
The project's RTX 3080 has faulty VRAM, so the lab never touches it unless you set `LAB_USE_GPU=1`.

Run every Phase 1 script from the project root: results are written to `results/` relative to the current folder.

## Setup (Phase 3: the engine)

The engine has its own environment on JAX 0.12.1 and never imports openpi. It reads openpi's checkpoints
from `~/.cache/openpi` (downloading them on first use).

```bash
uv sync --project engine
cd engine && uv run pytest -m "not checkpoint" -v   # fast: tiny random-weight model, CPU only
# also the real-checkpoint parity tests (minutes, ~10 GB RAM). The memory cap makes an out-of-memory
# kill hit only this command, never your editor:
systemd-run --user --scope -p MemoryMax=14G -p MemorySwapMax=4G uv run pytest -v
```

## Troubleshooting

- **`401 Invalid Credentials` while downloading a checkpoint:** a stale gcloud login. `reference/openpi_runner.py`
  already downloads anonymously; use it rather than calling openpi's download directly.
- **Out of memory loading a checkpoint on a 10 GB GPU:** the checkpoints are float32. Load through
  `openpi_runner.load_policy`, which casts to bf16 on the CPU first.
- **Results from two runs on the same GPU differ slightly:** see the noise floor in
  `docs/phase1-baseline.md`. On this project's RTX 3080 part of it is likely faulty VRAM (confirmed by
  `memtest_vulkan`, 2026-12-07): treat that card's results as timing-only.
- **Colab problems** (download refused, `labmaze` build failure, `busy 0.0 ms` in the trace summary): see
  "If something fails" in the [runbook](colab-tpu-runbook.md).
