# Phase 1 — baseline: stock openpi π0.5

Status: complete. RTX 3080 and Colab TPU v5e results, profiler traces for both, and noise floors
(3080 run-to-run, GPU vs. TPU). TPU runs used the [Colab runbook](colab-tpu-runbook.md).
Raw numbers: [results/phase1/](../results/phase1/). Terms are explained in the [primer](primer.md).

## Setup

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3080, 10 GB (Pop!_OS, driver 595.104.02) |
| TPU | Colab TPU v5e-1 (`TPU v5 lite`, 16 GB HBM), 24 host CPUs, 47 GB RAM |
| openpi | commit `215abfb217dbac7d5f1273282331b9b1866c0479` |
| JAX / jaxlib | 0.5.3 / 0.5.3 (CUDA 12 build on the 3080; TPU build with libtpu on Colab) |
| Flags | `XLA_PYTHON_CLIENT_PREALLOCATE=false`, no other XLA flags |
| Inputs | 32 real LIBERO frames (resized to 224×224 like openpi's LIBERO client), fixed noise per fixture |

Two changes from completely stock openpi, both outside the model math:
- **Weights are cast to bf16 on the CPU before moving to the GPU.** The checkpoint is float32;
  openpi's default casts on the GPU, which doesn't fit the 10 GB card. The weight values are identical.
- **Checkpoints download anonymously through gcsfs** (openpi's buckets are public). On the desktop a stale
  gcloud login broke the default path; on Colab, `gsutil` refused the large checkpoint files without its
  compiled `crcmod` module. Both machines now use the same download path.

## Latency (RTX 3080)

Protocol: spec §6. 1 compile + 5 warmup calls discarded, 200 timed calls, each blocked until the GPU finished.

| | `pi05_libero` (10 action tokens) | `pi05_droid` (15 action tokens) |
|---|---|---|
| **Device, 10 steps** p50 / p90 / p99 / max | **161.4** / 164.4 / 168.3 / 170.4 ms | **162.1** / 165.5 / 175.9 / 181.6 ms |
| Device, 1 step p50 | 124.7 ms | 125.3 ms |
| → prefix (images + prompt, once) | **120.6 ms** | 121.2 ms |
| → per denoising step | **4.08 ms** (×10 = 40.8 ms) | 4.09 ms |
| **End-to-end** p50 / p99 (numpy in → numpy out) | **166.8** / 175.4 ms | 167.9 / 177.2 ms |
| openpi's own `infer_ms` p50 / p99 | 135.6 / 143.7 ms | 136.2 / 144.6 ms |
| First call (mostly compilation) | 15.3 s | 17.1 s |
| Peak GPU memory | 6.66 GB | 6.66 GB |

## Latency (TPU v5e, Colab)

Same protocol and scripts as the 3080.

| | `pi05_libero` | `pi05_droid` |
|---|---|---|
| **Device, 10 steps** p50 / p90 / p99 / max | **52.7** / 52.9 / 53.1 / 53.7 ms | **52.4** / 52.6 / 52.8 / 53.2 ms |
| Device, 1 step p50 | 38.3 ms | 38.1 ms |
| → prefix (images + prompt, once) | **36.7 ms** | 36.5 ms |
| → per denoising step | **1.60 ms** (×10 = 16.0 ms) | 1.59 ms |
| **End-to-end** p50 / p99 | **61.7** / 64.1 ms | 60.6 / 62.8 ms |
| openpi's own `infer_ms` p50 | 0.25 ms (meaningless, see below) | 0.23 ms |
| First call (mostly compilation) | 4.2 s | 4.0 s |
| Peak device memory | 6.73 GB | 6.73 GB |

### 3080 vs. TPU v5e (`pi05_libero`)

| | RTX 3080 | TPU v5e | TPU speedup |
|---|---|---|---|
| Device p50 | 161.4 ms | 52.7 ms | 3.1× |
| Prefix | 120.6 ms | 36.7 ms | 3.3× |
| Per denoising step | 4.08 ms | 1.60 ms | 2.6× |
| End-to-end p50 | 166.8 ms | 61.7 ms | 2.7× |
| p99 − p50 (device) | 6.9 ms | 0.4 ms | |

The TPU is also far steadier: its p99 is only 0.4 ms above its p50.

### Measured vs. estimated (primer §2.5)

| Stage | Ideal estimate | Measured | Measured ÷ ideal |
|---|---|---|---|
| Prefix (compute-bound) | ~76 ms | 120.6 ms | **1.6×** |
| Suffix, 10 steps (bandwidth-bound) | ~8 ms | 40.8 ms | **5.1×** |
| Total (device) | ~85 ms | 161.4 ms | 1.9× |

TPU v5e (197 TFLOP/s bf16, 819 GB/s):

| Stage | Ideal estimate | Measured | Measured ÷ ideal |
|---|---|---|---|
| Prefix (compute-bound) | ~23 ms | 36.7 ms | **1.6×** |
| Suffix, 10 steps (bandwidth-bound) | ~7.8 ms | 16.0 ms | **2.1×** |
| Total (device) | ~31 ms | 52.7 ms | 1.7× |

**The 30 ms target is about the same as the v5e's ideal time for today's workload (~31 ms).**
Removing overhead alone can't reach it. The engine also has to do less work: skip the blank camera (E2),
shorten the prompt padding (E3), and read fewer weight bytes in the suffix (E4/E5).

### Findings

- **Per-step cost doesn't depend on the number of action tokens** (10 vs 15: 4.08 vs 4.09 ms). That matches
  primer §2.2: with so few tokens, each step is limited by moving weights and fixed costs, not by math.
- **The suffix is much further from its ideal than the prefix.** On the 3080 the prefix still takes ~75% of
  the time, but the suffix has the most waste relative to its ideal.
- **openpi's `policy_timing.infer_ms` undercounts** (B7 confirmed): it stops the timer before the device
  finishes. On the 3080 it reads ~26 ms low. On the TPU it reads **0.25 ms** for a 52.7 ms inference, because it
  only measures how long it takes to hand the work to the TPU. Don't use it for benchmarking.
- **Changing `num_steps` doesn't recompile** (the 1-step variant's first call took 124 ms). The step count is
  a runtime value in openpi's `while_loop`, so XLA can't know the trip count ahead of time (B5).
- **End-to-end adds ~5 ms** over device time (Python transforms, copying inputs to the GPU and results back).

## Hot paths (from the profiler trace)

`pi05_libero`, 5 steady-state inferences, [summary JSON](../results/phase1/nvidia-geforce-rtx-3080-pi05_libero-trace-summary.json).
View the full timeline by uploading `results/phase1/traces/gpu-pi05_libero/plugins/profile/*/perfetto_trace.json.gz`
to https://ui.perfetto.dev.

- Wall time per inference **163.1 ms**: GPU busy **157.3 ms**, idle **5.8 ms** (3.5%).
- **~7,750 kernels per inference.** XLA bundles most of them into CUDA graphs, which is likely why
  the idle gaps stay small despite the count.

| Kernel family | ms / inference | % of kernel time | Launches / inference | What it is |
|---|---|---|---|---|
| `gemm_fusion_dot` | 51.2 | 32.5% | 1,776 | matmuls fused with neighbours (XLA/Triton) |
| cutlass bf16 gemm (128×128, 32×4) | 21.8 | 13.9% | 18 | one big matmul per layer: the prefix's Gemma 2B MLP (18 layers) |
| cutlass bf16 gemm (128×128, 32×5) | 21.0 | 13.3% | 18 | the other big per-layer prefix MLP matmul |
| `loop_slice_fusion` | 16.9 | 10.7% | 559 | slicing arrays |
| `MemcpyD2D` | 16.7 | 10.6% | 958 | GPU-memory-to-GPU-memory copies |
| `loop_convert_fusion` | 5.7 | 3.6% | 1,109 | dtype conversions (bf16 ↔ f32) |
| `fusion` | 5.3 | 3.4% | 685 | other fused elementwise work |
| ampere bf16 gemm (64×3 stages) | 4.7 | 3.0% | 81 | cuBLAS matmuls |
| `input_reduce_fusion` | 4.3 | 2.7% | 292 | reductions (RMSNorm, softmax) |
| `loop_transpose_fusion` | 2.5 | 1.6% | 381 | transposes |

Reading it:
- **~64% of device time is matmuls**, as expected for a transformer.
- **~21% is copying and slicing** (`MemcpyD2D` + `loop_slice_fusion`, ~34 ms). Hypothesis: the Gemma
  layers are a loop over *stacked* weights, and XLA copies each layer's slice before the matmul reads it.
  That would read weights twice. **To verify in Phase 3** (step E1), by checking the HLO for
  `dynamic-slice` of the parameter stacks and testing an unrolled layer loop.

(The trace can't label most kernels by model part, because kernels inside CUDA graphs lose their scope
names. The prefix/suffix split in the Latency section comes from timing instead.)

### TPU v5e trace

`pi05_libero`, 5 steady-state inferences, [summary JSON](../results/phase1/tpu-v5-lite-pi05_libero-trace-summary.json).
TPU timestamps use the TPU's own clock, so the summary times each inference by the TPU's "XLA Modules"
events (one per run of the compiled program), not by the host's `infer_i` markers.

- Program run per inference **51.6 ms**, with **no idle gaps** inside it. The other ~1.1 ms of the 52.7 ms device
  time is launching the program and collecting its result.
- **~6,700 ops per inference.**

| Op family | ms / inference | % of op time | Launches / inference | What it is |
|---|---|---|---|---|
| `fusion` | 31.6 | 61.3% | 2,830 | fused ops, including the matmuls (XLA's TPU names don't separate them) |
| `dynamic-slice_bitcast_fusion` | 11.6 | **22.5%** | 558 | taking one slice out of a larger array |
| `bitcast_add_fusion` | 6.8 | 13.1% | 21 | few, large ops; to identify from the HLO in E1 |
| `convert_reduce_fusion` | 0.8 | 1.6% | 499 | dtype conversion + reduction (RMSNorm) |
| everything else | < 0.6 | < 1.5% | | |

Reading it:
- **`dynamic-slice` takes 22.5% of TPU time over 558 launches**, close to the 3080's 559 `loop_slice_fusion`
  launches. The stacked-weights hypothesis from the 3080 trace now shows up on the target hardware too. It's
  the single largest non-matmul cost, so it's the first thing E1 should check.

## Noise floor

> **Update (2026-12-07, Phase 2):** the RTX 3080 used here has faulty VRAM (bits stuck at 0 at fixed
> addresses; found by a pattern test, confirmed by `memtest_vulkan`; see
> [lab/lab1_elementwise/NOTES.md](../lab/lab1_elementwise/NOTES.md)). The same-GPU run-to-run numbers
> below, and the GPU side of the GPU-vs-TPU comparison, may be partly caused by it. Re-measure on a
> healthy device before Phase 3 fixes its parity tolerance. TPU numbers are unaffected.

| Comparison | worst max_abs | worst rel_l2 | Source |
|---|---|---|---|
| Same 3080, same process, repeated | 0 (bit-identical) | 0 | `test_model_space_shape_and_determinism` |
| Same 3080, two separate processes | **0.0049** | **0.0033** | [run-to-run JSON](../results/phase1/nvidia-geforce-rtx-3080-pi05_libero-run-to-run.json) |
| 3080 vs. TPU v5e, `pi05_libero` | **0.0079** | **0.0069** (mean 0.0042) | [JSON](../results/phase1/noise-floor-pi05_libero-gpu-vs-tpu.json) |
| Same 3080, two processes, `pi05_droid` | 0.259 | 0.018 (mean 0.0057) | [JSON](../results/phase1/noise-floor-pi05_droid-run-to-run.json) |
| 3080 vs. TPU v5e, `pi05_droid` | 0.159 | 0.024 (mean 0.0087) | [JSON](../results/phase1/noise-floor-pi05_droid-gpu-vs-tpu.json) |
| **CPU vs. TPU v5e, `pi05_libero`** (2026-12-07) | **0.0133** | **0.0087** (mean 0.0036) | [JSON](../results/phase1/noise-floor-pi05_libero-cpu-vs-tpu.json) |
| **CPU vs. TPU v5e, `pi05_droid`** (2026-12-07) | **0.254** | **0.024** (mean 0.0082) | [JSON](../results/phase1/noise-floor-pi05_droid-cpu-vs-tpu.json) |

The run-to-run difference is about one bf16 rounding step on a few values, amplified through 10 denoising
steps. Inputs and noise were verified identical. It shrinks but doesn't vanish with
`--xla_gpu_autotune_level=0` (0.0020) and doesn't go away with `--xla_gpu_deterministic_ops=true` (0.0051,
4-fixture runs). **Consequence for Phase 3:** the parity tolerance has to be at least this run-to-run
floor, not zero, and at least the GPU-vs-TPU distance.

**`pi05_droid` is much more sensitive than `pi05_libero`.** Its GPU-vs-TPU worst case (0.159) looks alarming,
but two runs on the *same* 3080 differ by even more (0.259). The likely reason is that the DROID model is
fed LIBERO frames, which are unlike its training data, so tiny rounding differences grow through the 10
denoising steps. The TPU computes the same thing as the GPU. **For Phase 3, use `pi05_libero` for tight
parity checks**, and give `pi05_droid` a tolerance of about its run-to-run floor.

**Re-measured on healthy hardware (2026-12-07, Phase 3 / E0 Task 1).** Because of the 3080's faulty VRAM,
openpi was rerun on the desktop CPU with exactly the TPU fixtures' inputs and noise
(`make_fixtures.py --inputs-from`). The bold CPU-vs-TPU rows are now **Phase 3's lossless tolerance**
(spec §7.3). The droid row settles the open question: two healthy devices also disagree by 0.25, so
droid's sensitivity on LIBERO frames is real, not the bad VRAM. The CPU run needed one XLA flag,
`--xla_disable_hlo_passes=while-loop-invariant-code-motion`: without it, openpi's XLA (JAX 0.5.3)
converts every stacked bf16 weight array to float32 up front on the CPU (~12 GB extra). With it, the
conversion happens one layer at a time. The values are the same; it only changes where the conversion happens.

## The 3 largest gaps, and what Phase 3 should try

These were written from the 3080 numbers. The TPU v5e results agree: prefix 1.6× its ideal (13.7 ms gap),
suffix 2.1× (8.2 ms gap), and `dynamic-slice` at 11.6 ms (22.5%). On the TPU, the three gaps are similar in size.

1. **Denoising loop: 40.8 ms measured vs ~8 ms ideal (~33 ms gap).** Each step should take ~0.8 ms (0.62 GB of
   weights at 760 GB/s) but takes 4.1 ms. Hypotheses, in order: (a) per-layer weight slices are copied out of
   the stacked parameter arrays on every step, reading weights twice (the trace shows ~34 ms per inference of
   `MemcpyD2D` + `loop_slice_fusion`, and the loop body runs 180 layer iterations vs. 18 in the prefix);
   (b) many small kernels and dtype conversions per layer. → **E1** (check the HLO for `dynamic-slice` of
   weight stacks; try an unrolled layer loop and a fixed-trip denoising loop), then **E4/E5** (smaller weights).
2. **Prefix: 120.6 ms vs ~76 ms ideal (~45 ms gap).** One of the three camera slots is blank in both configs
   but still goes through SigLIP and adds 256 tokens to Gemma's input. Text is padded to 200 tokens.
   → **E2** (skip blank cameras: ~25% fewer prefix FLOPs) and **E3** (prompt length buckets). The two big
   per-layer cutlass matmuls (~43 ms) are the prefix MLP; their efficiency vs. tensor-core peak is worth
   checking on TPU, where the hardware differs.
3. **Copying and slicing: ~34 ms of device time (21%) that isn't math at all.** Spread over prefix and
   suffix; addressed by the same work as gap 1 (E1). If the hypothesis holds, this is the cheapest large win.

## Surprises

- The checkpoints are **float32** (12.4 GB each), and openpi's default loading doesn't fit a 10 GB card.
- Outputs aren't bit-identical **between processes** on the same GPU (see Noise floor).
- **~7,750 kernels per inference**, yet the GPU is idle only 3.5% of the time, thanks to CUDA graphs.
- Compilation takes **15–17 s** on the 3080 and **~4 s** on the TPU, so a robot server must compile at startup,
  never on the first request.
- On Colab, `gsutil` couldn't download the `pi05_libero` checkpoint (it needs a compiled `crcmod` for large
  multi-part files), although `pi05_droid` downloaded fine.
- `pi05_droid` outputs vary between runs far more than `pi05_libero`'s: worst max_abs 0.259 vs. 0.0049 (see Noise floor).
