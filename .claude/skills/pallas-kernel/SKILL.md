---
name: pallas-kernel
description: Use when writing, testing, benchmarking or tuning a Pallas kernel in this project — the Phase 2 toy lab (tiled elementwise, tiled matmul, W8A16/W4A16 quantized matmul) or Phase 3 engine kernels — on the RTX 3080 (Triton backend), Colab/Cloud TPU (Mosaic backend) or interpret mode.
---

# Pallas kernels in this project

Inference-only and single-device: batch size 1, no gradients, no sharding. Ignore any
guidance about gradient parity, `shard_map` or multi-device tuning in the vendored references.

## Where each check runs (decided 2026-12-07)

| Check | Where | How |
|---|---|---|
| Correctness (simulated) | desktop, **CPU only** | interpret-mode tests; `cd lab && uv run pytest` defaults to `JAX_PLATFORMS=cpu` |
| Compiles for TPU (block-shape rules, Mosaic front end) | desktop, **CPU only** | `common.tpu_lower.lower_for_tpu(fn, *specs)`; `uv run python -m tools.precheck_tpu` for every sweep config |
| Real compile (incl. VMEM limits), correctness on chip, all timing | **Colab TPU** | `lab/colab/run_lab_tpu.sh` |
| RTX 3080 | not used (faulty VRAM) | opt in only with `LAB_USE_GPU=1` |

Every new TPU kernel gets a test in `tests/test_tpu_lowering.py` at its real shapes, and new sweep axes go
through `tools/precheck_tpu.py`, so Colab sessions measure instead of debug.

## Backends: know which one you're on

| Device | Lowering | What carries over | What doesn't |
|---|---|---|---|
| RTX 3080 (Ampere, sm_86) | **Triton** (`pl.pallas_call` default on GPU) | grid, `BlockSpec`, index maps, refs, correctness | VMEM, `pltpu` memory spaces, scratch buffers, `dimension_semantics`, DMA, TPU tile alignment, all perf numbers |
| TPU (v5e on Colab; TRC later) | **Mosaic TPU** | everything | — |
| CPU | `interpret=True` | correctness of TPU-style kernels, including `pltpu` features | timing (meaningless) |

Mosaic GPU needs Hopper or newer, so it isn't available on the 3080. Don't follow advice to "prefer
Mosaic GPU". (JAX 0.12 warns that the Triton backend is deprecated; the lab filters that warning.)

**Triton block limit (measured in Phase 2):** keep each Triton program at ≤ 32,768 elements
(e.g. a (32, 1024) block or a 128×256 f32 accumulator). Bigger blocks spill registers, only get slower and
compile very slowly (`lab/lab1_elementwise/kernel.py`, `MAX_TRITON_BLOCK_ELEMS`). Always wrap `pallas_call`
in `jax.jit`: un-jitted, it recompiles on every call.

**This RTX 3080 has faulty VRAM** (bits stuck at 0 at fixed addresses; confirmed by `memtest_vulkan`,
2026-12-07). Random wrong values on it are not evidence of a kernel bug. Check correctness in interpret
mode and on the TPU; treat 3080 results as timing-only, and always gate timings with an output check. Keep TPU-only code in `*_tpu.py` and Triton-friendly code in `*_gpu.py` when a kernel
needs both. Test TPU kernels in interpret mode locally before spending Colab time.

## Every kernel follows the same loop

1. **Reference** in plain `jnp`. Obvious, not clever. It's both the correctness oracle and the XLA baseline.
2. **Kernel.** Choose the grid and `BlockSpec`s, and write the body against refs.
3. **Correctness test** (pytest) vs. the reference over a small shape grid plus the real π0.5 shapes
   (spec §7 Phase 2). Report max-abs and mean-abs error, not just `allclose`. bf16 tolerance comes
   from the reference computed in float32.
4. **Roofline first, then benchmark.** Before timing, write down the FLOPs, bytes and intensity, and
   whether the kernel should be compute- or memory-bound on this device (primer §2.2, §2.4 spec table).
   Then benchmark with the `benchmark` skill's rules and report achieved GB/s or TFLOP/s as % of peak,
   next to the XLA version.
5. **Block-size sweep**, one axis at a time. Record failures as failures, not as slow timings, and check
   each config's output before timing it (`common.kbench.sweep(check=...)`): a fast wrong config is not a result.
   Expect opposite trends per device: on the 3080 small blocks (1K–8K elements) won; on the TPU, big blocks
   win (one core walks the grid at ~0.22 µs per step) until VMEM runs out.
6. **Study notes** (see the `study-notes` skill): explain the grid, the tile choice and the roofline result.

## TPU specifics (Mosaic)

- Accumulate matmuls in f32: `preferred_element_type=jnp.float32` on `jnp.dot`/`lax.dot_general` inside the kernel.
- Reduction axis goes last in the grid, with `dimension_semantics=(..., "arbitrary")`; independent axes are `"parallel"`.
  Accumulators live in a VMEM scratch buffer (`scratch_shapes=[pltpu.VMEM(...)]`), zeroed when the reduction index is 0
  and written out at the last one.
- Block shapes: last two dims should be multiples of (8, 128) for 32-bit types (bf16 packs to (16, 128)), or equal to the full dim.
  Small-M activations (M = 10–50 action tokens) usually mean blocking the full M and tiling N/K.
- Scoped VMEM limit, plus `LIBTPU_INIT_ARGS` values by generation: `references/marin/tpu-tips.md`.
- Add `cost_estimate=pl.CostEstimate(flops=..., bytes_accessed=..., transcendentals=...)` to each `pallas_call`
  so XLA schedules around it sensibly.

## Quantized matmul (Lab 3 / E4–E5)

- Layout: weights `(K, N)` int8, or int4 packed two per int8 byte along K; scales `(K // group, N)` in bf16,
  group size 128.
- Dequantize inside the kernel after loading the weight tile (unpack → convert → scale), then multiply in bf16
  with an f32 accumulator.
- The correctness reference is **dequantize-then-matmul in `jnp` on the same quantized weights**, not the
  original bf16 weights. Accuracy loss from quantization is measured separately (spec §7.3).

## When performance is unclear

Read `references/marin/performance-workflow.md` (iteration loop, stop-tuning criteria) and, on TPU,
`references/marin/reference/llo.md` (HLO/LLO/Mosaic dumps, comparing against XLA). For the shape of a
reusable kernel API in Phase 3 (reference/xla/pallas implementations, fallback order, block-size config),
read `references/marin/api-patterns.md`.

## Docs

- Pallas: https://docs.jax.dev/en/latest/pallas/index.html
- Pallas TPU (pipelining, matmul tutorial, hardware reference): https://docs.jax.dev/en/latest/pallas/tpu/index.html
- Check the installed JAX version's API before using anything from `latest` docs. Pallas changes between releases.
