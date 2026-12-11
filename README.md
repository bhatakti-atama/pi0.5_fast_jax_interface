# π0.5 on a TPU: 52.7 → 26.8 ms, with openpi's answers

[![tests](https://github.com/bhatakti-atama/pi0.5_fast_jax_interface/actions/workflows/tests.yml/badge.svg)](https://github.com/bhatakti-atama/pi0.5_fast_jax_interface/actions/workflows/tests.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bhatakti-atama/pi0.5_fast_jax_interface/blob/v0.1.0/colab/reproduce.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A low-latency inference engine for Physical Intelligence's **π0.5** vision-language-action model
(the JAX model in [openpi](https://github.com/Physical-Intelligence/openpi)), for one robot asking for one
action chunk at a time (batch size 1).

On a **TPU v5e-1**, it answers in **26.8 ms** (typical, p50) where stock openpi takes **52.7 ms**:
**1.97× faster**. Every action matches openpi's within openpi's own CPU-vs-TPU rounding noise. No
quantization and no fewer denoising steps: the same model, doing less wasted work.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/latency-dark.svg">
  <img src="docs/assets/latency-light.svg" alt="Device time per inference on a TPU v5e-1 (pi05_libero, p50): openpi 52.7 ms, E0 43.2 ms, E2 34.2 ms, E3 30.5 ms, E9 26.8 ms; target 30 ms.">
</picture>

## Results

Device time per inference (10 denoising steps) on a TPU v5e-1, batch size 1, 200 timed runs each.
p99 = the slowest 1 in 100.

<!-- results-table -->
| Step | `pi05_libero` p50 / p99 | `pi05_droid` p50 / p99 | Speedup vs openpi (libero) |
|---|---|---|---|
| openpi (stock, JAX 0.5.3) | 52.70 / 53.08 ms | 52.36 / 52.78 ms | 1.00× |
| E0 parity engine | 43.15 / 43.37 ms | 43.15 / 43.39 ms | 1.22× |
| E2 skip empty camera | 34.23 / 34.67 ms | 34.20 / 34.53 ms | 1.54× |
| E3 prompt buckets | 30.50 / 30.90 ms | 31.21 / 32.05 ms | 1.73× |
| E9 precomputed adaRMS | 26.79 / 27.05 ms | 27.39 / 27.62 ms | 1.97× |
<!-- results-table -->

- **Same answers at every step.** Each step passes parity on 32 recorded requests per config, on TPU and
  CPU. Its worst error stays within the noise floor, i.e. how far openpi's own CPU and TPU answers differ.
  E9 on TPU: 69% / 45% of the floor (libero, max abs / rel L2), 69% / 53% (droid).
- **Steady.** p99 is within 3% of p50 at every step. For a robot, predictable matters as much as fast.
- **Honest accounting.** E0 does exactly openpi's math on a newer JAX (0.12.1 vs 0.5.3), and its 9.5 ms
  most likely comes from that newer compiler, not from this project. The engine's own optimizations (E2, E3,
  E9) account for 16.4 ms. The ≤ 30 ms target was met at E9.

Every number above is generated from the committed result files in [results/](results/)
([engine/tools/showcase.py](engine/tools/showcase.py)). Full write-ups: [docs/phase3-results.md](docs/phase3-results.md).

## How: four lossless steps

| Step | What it removes | Why the answers don't change |
|---|---|---|
| **E0** parity engine | openpi's framework overhead: plain JAX functions, a lean loader, current JAX | Same math, same dtypes at every step, checked stage by stage against openpi |
| **E2** skip the empty camera | Both configs leave one of 3 camera slots blank, but openpi still encodes it: 256 masked image tokens through SigLIP and all 18 Gemma layers. Also encodes the cameras in one batch | Masked tokens get exactly zero attention weight, so no real token ever read them |
| **E3** prompt buckets | Prompts are padded to 200 tokens, but libero's are 14–21. The engine trims to the smallest of 32/64/128/200 that fits; each length is compiled once at startup | Padding is masked too; nothing is cut that a real token could see |
| **E9** precompute adaRMS | Each denoising step read 0.23 GB of adaRMS kernels only to turn the timestep into 37 scale/shift/gate vectors. Those depend only on the timestep, which is the same for every request, so they're computed once per step count | Same functions, same float32 times (0.79999995, not 0.8). The parity numbers are identical to E3's |

E1 (an overhead pass) was dropped after a trace showed the newer compiler had already removed its target.

## What's left

The engine now runs at about **1.29× its ideal** (an estimate from the chip's peak compute and memory
bandwidth: ~20.7 ms for this workload).

**Without changing the answers** (small):
- **Denoising steps:** the MLP, two thirds of each step, already reads its weights at ~700 GB/s, the
  practical limit measured on this chip. Getting the rest of the step there is worth ~0.9 ms per inference.
- **Prefix** (images + prompt, 16.8 ms vs ~13 ms ideal): each prompt token already costs about its
  arithmetic (~22 µs). Maybe 1–2 ms with a lot of work.
- **Host:** end to end (numpy in, numpy out) takes 29.8 ms, so ~3 ms per request is preprocessing and
  transfer on the CPU. That's the largest gap this side of the answers.

**Changing the answers a little** (estimates; each needs a task-level check that the robot still succeeds):
- 8- or 4-bit weights for the action expert: ~5–7 ms.
- Fewer denoising steps (10 → 5): ~5 ms.
- 8-bit prefix on the TPU's int8 units: up to several ms.

Together these could plausibly reach ~12–15 ms. They're deliberately not done yet. The roadmap is in the
[design spec](docs/superpowers/specs/2026-12-04-pi05-tpu-inference-engine-design.md) §7.

## Reproduce

**On a TPU (the numbers above):** open [colab/reproduce.ipynb](colab/reproduce.ipynb) in Colab (badge
at the top) with a **TPU v5e-1** runtime and run the cells. It clones this repo and runs E0 → E2 → E3 → E9
on your TPU, checking each step against openpi's committed answers. Then it prints your numbers next to
the committed ones. It needs no openpi install and no files of yours. It takes ~15 min to install, then
~10–15 min per config (the first run downloads openpi's ~12 GB checkpoint). Colab's free tier may not offer
a v5e-1; on another TPU type, compare the speedups within your run, not the milliseconds.

**On any machine (CPU only):**
```bash
uv sync --project engine
cd engine
uv run pytest -m "not checkpoint" -q        # ~75 s: a tiny random-weight model, no download
uv run python -m tools.precheck_tpu          # compiles the real model's TPU programs from shapes alone
uv run python -m bench.parity --config pi05_libero --variant e9 \
    --fixtures ../results/fixtures/pi05_libero/cpu \
    --floor ../results/phase1/noise-floor-pi05_libero-cpu-vs-tpu.json --label my-cpu
                                             # parity on the real checkpoint: ~12 GB download, ~10 GB RAM
```

## Use it

```python
import numpy as np
from models.pi05.engine import Pi05Engine   # run from engine/ (see the runnable example below)

engine = Pi05Engine.load("pi05_libero")   # downloads openpi's checkpoint on first use
engine.warmup()                           # compiles every prompt length once (~25 s on a v5e)
noise = np.random.default_rng().standard_normal((10, 32)).astype(np.float32)
actions = engine.infer(obs, noise)        # obs: openpi's LIBERO observation dict (images, state, prompt)
                                          # → robot actions [10, 7]; noise: a fresh draw per call
```

A runnable version, using a recorded LIBERO frame: `cd engine && uv run python -m examples.run_engine`
([engine/examples/run_engine.py](engine/examples/run_engine.py)). Configs: `pi05_libero`, `pi05_droid`.
Run it on a TPU: on a CPU it works, but each call takes ~3 s.

## Repo map

| Path | What's there |
|---|---|
| [engine/](engine/) | The engine (JAX 0.12.1, never imports openpi), its benchmarks (`bench/`), tools and tests |
| [reference/](reference/) | Stock openpi baseline: benchmark, traces, fixture and noise-floor makers |
| [lab/](lab/) | Phase 2 Pallas kernel lab (elementwise and matmul kernels, GPU and TPU) |
| [results/](results/) | Every measurement as JSON with its metadata, plus the parity fixtures |
| [colab/](colab/) | The reproduction notebook |

## Docs

| Doc | For |
|---|---|
| [docs/primer.md](docs/primer.md) | The model, the hardware (TPU, memory bandwidth), JAX/XLA/Pallas, a glossary |
| [docs/study-notes.md](docs/study-notes.md) | The whole project as a study guide, with self-check questions |
| [docs/phase3-results.md](docs/phase3-results.md) | Each engine step: latency, parity, traces, lessons |
| [docs/phase1-baseline.md](docs/phase1-baseline.md) · [docs/phase2-lab.md](docs/phase2-lab.md) | The openpi baseline · the Pallas kernel lab |
| [Design spec](docs/superpowers/specs/2026-12-04-pi05-tpu-inference-engine-design.md) | Goals, bottlenecks, roadmap, decisions |
| [docs/project-log.md](docs/project-log.md) | The phase-by-phase log and per-phase setup (the old README) |
| [docs/colab-tpu-runbook.md](docs/colab-tpu-runbook.md) | The working Colab runbook for every phase |

## Licenses and data

- **Code:** [MIT](LICENSE).
- **Model weights** aren't in this repo. The engine downloads openpi's public checkpoints, which come with
  openpi's terms (Apache-2.0) and Gemma's terms for the PaliGemma-based weights.
- **Parity fixtures** ([results/fixtures/](results/fixtures/README.md)): 32 frames from the LIBERO dataset
  (CC-BY 4.0; Liu et al., *LIBERO*, arXiv:2306.03310) and openpi's outputs for them.

## Citation

See [CITATION.cff](CITATION.cff). Built on [openpi](https://github.com/Physical-Intelligence/openpi) by
Physical Intelligence, and measured on Google Colab TPUs.
