# π0.5 TPU inference engine

An open-source, low-latency inference engine for Physical Intelligence's π0.5
vision-language-action model (the JAX version in
[openpi](https://github.com/Physical-Intelligence/openpi)), targeting Google
Cloud TPUs at batch size 1: one robot sends one observation and gets one
action chunk back as fast and as consistently as possible.

## Status

| Phase | What | State |
|---|---|---|
| 1. Baseline | Measure, profile and record stock openpi π0.5 on an RTX 3080 and a TPU v5e | **done** (2026-12-05) |
| 2. Pallas lab | Practice kernels: elementwise → tiled matmul → W8A16/W4A16 quantized matmul | next |
| 3. Engine | Our own π0.5 inference engine; target ≤ 30 ms p50 on a v5e-1 | not started |

Phase 1 results (`pi05_libero`, device time, typical (p50) / worst 1 in 100 (p99)):

| | RTX 3080 | TPU v5e | Ideal on v5e |
|---|---|---|---|
| Whole inference | 161.4 / 168.3 ms | 52.7 / 53.1 ms | ~31 ms |
| Images + prompt (prefix) | 120.6 ms | 36.7 ms | ~23 ms |
| 10 denoising steps | 40.8 ms | 16.0 ms | ~7.8 ms |

Details, profiles and the gaps Phase 3 should attack: [docs/phase1-baseline.md](docs/phase1-baseline.md).

## Docs

| Doc | What it's for |
|---|---|
| [docs/primer.md](docs/primer.md) | Start here: the model, the hardware, the tools, a glossary |
| [docs/phase1-baseline.md](docs/phase1-baseline.md) | Phase 1 results: latency, traces, noise floor, the 3 largest gaps |
| [Design spec](docs/superpowers/specs/2026-12-04-pi05-tpu-inference-engine-design.md) | Goals, bottlenecks (B1–B8), phases, Phase 3 roadmap (E0–E8) |
| [Phase 1 plan](docs/superpowers/plans/2026-12-04-phase1-baseline.md) | The task-by-task plan, plus as-built notes |
| [docs/colab-tpu-runbook.md](docs/colab-tpu-runbook.md) | Copy-paste Colab cells to rerun Phase 1 on a TPU |

## Setup (Phase 1: stock openpi)

```bash
git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi third_party/openpi
git -C third_party/openpi checkout 215abfb217dbac7d5f1273282331b9b1866c0479
git -C third_party/openpi submodule update --init --recursive
cd third_party/openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e . && cd -

# check it works
uv run --project third_party/openpi pytest reference/tests/test_env.py -v
```

Run every script from the project root: results are written to `results/` relative to the current folder.

## Troubleshooting

- **`401 Invalid Credentials` while downloading a checkpoint:** a stale gcloud login. `reference/openpi_runner.py`
  already downloads anonymously; use it rather than calling openpi's download directly.
- **Out of memory loading a checkpoint on a 10 GB GPU:** the checkpoints are float32. Load through
  `openpi_runner.load_policy`, which casts to bf16 on the CPU first.
- **Results from two runs on the same GPU differ slightly:** expected. See the noise floor in
  `docs/phase1-baseline.md`.
- **Colab problems** (download refused, `labmaze` build failure, `busy 0.0 ms` in the trace summary): see
  "If something fails" in the [runbook](docs/colab-tpu-runbook.md).
