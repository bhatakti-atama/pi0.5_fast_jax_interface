# Parity fixtures

These files let anyone check that the engine gives openpi's answers, without installing openpi.

Each set holds 32 requests (`f00.npz` … `f31.npz`) and a `meta.json` with how and where it was made. Each
request contains:
- one raw observation (two camera images, the robot state, the task prompt),
- a fixed noise sample,
- **stock openpi's output** for that observation and noise.

| Folder | Made by | Used for |
|---|---|---|
| `pi05_libero/tpu/`, `pi05_droid/tpu/` | openpi on a TPU v5e (JAX 0.5.3) | parity on a TPU, and the timed request (`f00`) |
| `pi05_libero/cpu/`, `pi05_droid/cpu/` | openpi on a CPU, same inputs as the TPU set | parity on a CPU |

The tolerance is the noise floor, i.e. how far openpi's own CPU and TPU answers differ on these inputs:
`results/phase1/noise-floor-<config>-cpu-vs-tpu.json`.

**How they were made:** `reference/make_fixtures.py`, run with stock openpi at commit
`215abfb217dbac7d5f1273282331b9b1866c0479` (Phase 1; see `docs/phase1-baseline.md`). The droid sets reuse
the same frames, mapped to droid's camera layout.

**Data and attribution:** the camera frames, states and prompts are 32 frames from episodes 0–3 of the
LIBERO dataset as published by Physical Intelligence on Hugging Face (`physical-intelligence/libero`),
licensed **CC-BY 4.0**. Please cite LIBERO if you use them:

> Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu, Peter Stone.
> *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning.* NeurIPS 2023 Datasets and
> Benchmarks. arXiv:2306.03310.

The other folders that `make_fixtures.py` and the debugging tools write here (`activations/`,
`model_inputs/`, GPU sets) aren't committed.
