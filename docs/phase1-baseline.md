# Phase 1 — baseline: stock openpi π0.5

Status: 3080 results complete; TPU results pending (Colab run, Task 9).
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
names. The prefix/suffix split below comes from timing instead.)
