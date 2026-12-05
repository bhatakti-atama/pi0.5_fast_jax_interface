# Phase 1 — baseline: stock openpi π0.5

Status: 3080 results complete. TPU results and the GPU-vs-TPU noise floor are pending the Colab run
([runbook](colab-tpu-runbook.md)).
Raw numbers: [results/phase1/](../results/phase1/). Terms are explained in the [primer](primer.md).

## Setup

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3080, 10 GB (Pop!_OS, driver 595.104.02) |
| openpi | commit `215abfb217dbac7d5f1273282331b9b1866c0479` |
| JAX / jaxlib | 0.5.3 / 0.5.3 (CUDA 12, installed by uv) |
| Flags | `XLA_PYTHON_CLIENT_PREALLOCATE=false`, no other XLA flags |
| Inputs | 32 real LIBERO frames (resized to 224×224 like openpi's LIBERO client), fixed noise per fixture |

Two changes from completely stock openpi, both outside the model math:
- **Weights are cast to bf16 on the CPU before moving to the GPU.** The checkpoint is float32;
  openpi's default casts on the GPU, which doesn't fit the 10 GB card. The weight values are identical.
- **Checkpoints download anonymously** (openpi's buckets are public; a stale gcloud login broke the default path).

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

### Measured vs. estimated (primer §2.5)

| Stage | Ideal estimate | Measured | Measured ÷ ideal |
|---|---|---|---|
| Prefix (compute-bound) | ~76 ms | 120.6 ms | **1.6×** |
| Suffix, 10 steps (bandwidth-bound) | ~8 ms | 40.8 ms | **5.1×** |
| Total (device) | ~85 ms | 161.4 ms | 1.9× |

### Findings

- **Per-step cost doesn't depend on the number of action tokens** (10 vs 15: 4.08 vs 4.09 ms). That matches
  primer §2.2: with so few tokens, each step is limited by moving weights and fixed costs, not by math.
- **The suffix is much further from its ideal than the prefix.** On the 3080 the prefix still takes ~75% of
  the time, but the suffix has the most waste relative to its ideal.
- **openpi's `policy_timing.infer_ms` undercounts by ~26 ms** compared with blocked device timing (B7
  confirmed): it stops the timer before the GPU finishes. Don't use it for benchmarking.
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

## Noise floor

| Comparison | worst max_abs | worst rel_l2 | Source |
|---|---|---|---|
| Same 3080, same process, repeated | 0 (bit-identical) | 0 | `test_model_space_shape_and_determinism` |
| Same 3080, two separate processes | **0.0049** | **0.0033** | [run-to-run JSON](../results/phase1/nvidia-geforce-rtx-3080-pi05_libero-run-to-run.json) |
| GPU vs. TPU | pending | pending | `reference/noise_floor.py` after the Colab run |

The run-to-run difference is about one bf16 rounding step on a few values, amplified through 10 denoising
steps. Inputs and noise were verified identical. It shrinks but doesn't vanish with
`--xla_gpu_autotune_level=0` (0.0020) and doesn't go away with `--xla_gpu_deterministic_ops=true` (0.0051,
4-fixture runs). **Consequence for Phase 3:** the parity tolerance has to be at least this run-to-run
floor, not zero, and at least the GPU-vs-TPU distance once measured.

## The 3 largest gaps, and what Phase 3 should try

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
- Compilation takes **15–17 s**, so a robot server must compile at startup, never on the first request.
