# Phase 2: Pallas lab

Status: complete (2026-12-07) for Labs 1 and 2, on the RTX 3080 (Triton backend) and a Colab TPU v5e-1
(Mosaic backend). Lab 3 (quantized matmul) was deferred by the user on 2026-12-06 to focus on the memory
bottleneck first. Terms are explained in the [primer](primer.md); the detailed tables and the reasoning
behind each curve are in the per-lab notes.

| | Code | Notes | Raw results |
|---|---|---|---|
| Lab 1: tiled elementwise `gelu(x·scale + bias)` | [lab/lab1_elementwise/](../lab/lab1_elementwise/) | [NOTES.md](../lab/lab1_elementwise/NOTES.md) | [results/phase2/](../results/phase2/) `*-lab1-gelu-sweep.json` |
| Lab 2: tiled matmul (prefix and suffix shapes) | [lab/lab2_matmul/](../lab/lab2_matmul/) | [NOTES.md](../lab/lab2_matmul/NOTES.md) | [results/phase2/](../results/phase2/) `*-lab2-matmul-sweep.json` |

Setup: lab environment on JAX 0.12.1 (`lab/pyproject.toml`), separate from openpi's 0.5.3. Device view,
p50 over 100 calls; every sweep config's output is checked against an f32 reference before it's timed.

Tests: on the 3080, all GPU and interpret-mode tests pass (only the TPU-only tests skip). On the v5e, the
real-TPU tests passed on the first run; the TPU interpret-mode tests failed there because the run script
hid the CPU from JAX (`JAX_PLATFORMS=tpu`; interpret mode calls back into the CPU). Re-run with
`JAX_PLATFORMS=tpu,cpu`, all 13 passed. Logs: [tpu-tests.log](../results/phase2/tpu-tests.log) (first run)
and [tpu-tests-rerun.log](../results/phase2/tpu-tests-rerun.log). `lab/colab/run_lab_tpu.sh` now sets `JAX_PLATFORMS=tpu,cpu`.

**The RTX 3080 used here has faulty VRAM** (bits stuck at 0 at fixed addresses; found by a pattern test
and confirmed by `memtest_vulkan`, 2026-12-07). Its timings were all gated by an output check, but treat
3080 results as timing-only; correctness rests on interpret mode and the TPU.

**Commit hashes in result files:** each JSON's `project_commit` names the commit it was measured at
(e.g. `8b2814a`). Phase 2 was later squashed into a single commit on `main`, so those hashes live in the
tag `phase2-pre-squash`, which keeps the original history: `git show phase2-pre-squash`,
`git log phase2-pre-squash`.

## Results

| | RTX 3080 | TPU v5e |
|---|---|---|
| **Lab 1**, best block | (8, 256): 588 GB/s, **77% of peak BW** (DoD ≥ 70%: met) | (512, 1024): 416 GB/s, 51% of peak |
| Lab 1, XLA | 548 GB/s | 407 GB/s |
| **Lab 2 prefix** (968×2048×16384, compute-bound) | 82.5% of peak FLOP/s, **91% of XLA's speed** | 48% of peak FLOP/s, **88% of XLA's speed** |
| **Lab 2 suffix** (16×1024×4096, memory-bound) | 61% of peak BW, **99% of XLA's speed** | 44% of peak BW, **112% of XLA's speed** |

The prefix "% of XLA" figures predate a harness fix that removed a ~0.06–0.1 ms bias against Pallas
([Lab 2 notes](../lab/lab2_matmul/NOTES.md)); they're pessimistic for our kernel until re-run.

Definition of done (spec §7 Phase 2):
- Lab 1: correct; ≥ 70% of peak bandwidth on the 3080 (77%); runs on the TPU; sweep tables and the
  too-small/too-large explanation for both devices. **Met.**
- Lab 2: correct within bf16 tolerance on both devices; % of `jnp.dot` and % of roofline for each shape
  and device; compute- vs. memory-bound explained with primer §2.2. **Met.**
- Lab 3: deferred.

## What we learned

1. **Block size follows the hardware's execution model.** On the 3080, Lab 1 was fastest with *small*
   blocks (1K–8K elements per program): many programs in flight keep HBM busy, and big tiles overflow a
   thread's registers. On the TPU, *big* blocks won: one TensorCore walks the grid step by step at
   ~0.22 µs per step, so fewer steps is better, until a block no longer fits in VMEM.
2. **XLA is hard to beat on simple ops.** Lab 1 tied XLA on both devices, because XLA already fuses
   elementwise chains. Hand-written kernels pay off where XLA does something wasteful, which is exactly
   what we're looking for in Phase 3.
3. **Fixed per-call cost on the TPU: estimated ~0.19 ms.** From an interactive probe (reads of 128 MiB
   and 256 MiB; two points, so an estimate, not a saved measurement): the extra data streamed at
   ~700 GB/s (85% of peak). If that holds, single-call timings of sub-millisecond kernels are dominated by
   this overhead, and Lab 1's "51% of peak" is mostly overhead, not memory. The probe is now a script
   (`lab/probes/tpu_overhead.py`, three sizes + a line fit, saves a result file); rerun it on the next
   Colab session to turn the estimate into a measurement.
4. **When a kernel "beats XLA" by a lot, read the compiled HLO.** Our first 3080 suffix result showed a
   2.4× win that was really XLA merging the benchmark's 16 matmuls by copying 128 MB of weights. Fixed;
   pinned by a test.
5. **Random wrong results can be hardware.** Corrupted values on the 3080 were first blamed on Triton
   (they clustered around big blocks, and a redzone mismatch sat at the same address in every run). A
   one-minute pattern test showed bits stuck at 0 in the card's VRAM, and `memtest_vulkan` confirmed it.
   A fixed bad cell is deterministic too. Output checks before timing kept every wrong number out of
   the results.

## What this means for Phase 3

**The suffix's memory bottleneck on the TPU is real and very likely still has room, without
quantization.** Phase 1's openpi denoising step streams its ~0.62 GB of weights at ~390 GB/s (1.60 ms per
step, a difference of two runs, so the fixed per-call cost cancels). This TPU's practical streaming rate
is estimated at ~700 GB/s (see lesson 3; to be confirmed with the saved probe). If so, about 45% of each
step is waste around the matmuls, and on the 3080 the same matmul alone runs at 1.6× its ideal
while openpi's step runs at 5.1×. Both point at **E1** (B8: weight slices copied out of stacked arrays,
plus many small ops per layer) as the first engine step.

Carried into Phase 3:
- **Workflow (user decision):** local checks on the CPU only, no GPU: interpret-mode tests for correctness
  and cross-lowering for TPU (`lab/common/tpu_lower.py`, `lab/tools/precheck_tpu.py`) to catch compile
  errors before Colab. Real-TPU correctness and all timing on Colab.
- **Benchmarking:** time kernels on-device (profiler) or as differences, never as single sub-millisecond
  calls; give amortized benchmarks distinct inputs; check outputs before timing.
- **TPU kernel shape for small-M matmuls:** full K in one block, wide N tiles, as few grid steps as
  possible. Starting point from the sweep: bm = 16, bn = 1024, bk = K.
- **Ideas not yet tried:** split-K for the suffix on GPU (more parallelism); raising the scoped VMEM
  limit on TPU to allow bigger blocks.

## Surprises

- The 3080's VRAM is faulty. It looked like a Triton bug for most of a day; the deterministic redzone
  address seemed to prove software, but a fixed bad memory cell gives the same address every run too.
- Phase 1's same-GPU run-to-run noise floor (outputs differing between processes, which XLA's
  determinism flags didn't remove) was measured on this card and may be partly the faulty VRAM. Worth
  re-measuring on a healthy device before Phase 3 sets its parity tolerance.
- On the TPU, "read-only" and "read + write" calls of the same size took similar time: the fixed per-call
  cost hid the difference until we varied the size.
- Colab sets `LIBTPU_INIT_ARGS=--xla_tpu_use_enhanced_launch_barrier=true` by itself; it is recorded in
  the TPU result files.
