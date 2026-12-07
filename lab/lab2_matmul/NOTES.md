# Lab 2 notes: tiled matmul on π0.5's prefix and suffix shapes

Kernels: [matmul_gpu.py](matmul_gpu.py) (Triton, K loop inside each program) and
[matmul_tpu.py](matmul_tpu.py) (Mosaic, K on the grid with a VMEM accumulator). Benchmark: [bench.py](bench.py).
Raw results: [results/phase2/nvidia-geforce-rtx-3080-lab2-matmul-sweep.json](../../results/phase2/nvidia-geforce-rtx-3080-lab2-matmul-sweep.json).

## Roofline (before timing anything)

For (M×K) @ (K×N) in bf16: FLOPs = 2·M·K·N; bytes ≈ 2·(M·K + K·N + M·N), reading each operand once.
When M is small, the weight matrix (K·N) is almost all the bytes, so **intensity ≈ M** (primer §2.2:
"the number of tokens is the arithmetic intensity").

| Shape | M×K×N | FLOPs | Bytes | Intensity | 3080 (ridge ~78) | v5e (ridge ~240) | Ideal on 3080 |
|---|---|---|---|---|---|---|---|
| prefix_mlp | 968×2048×16384 | 65.0 G | 103 MB | **632** | compute-bound | compute-bound | 1101 µs (FLOPs) |
| suffix_mlp | 16×1024×4096 | 0.13 G | 8.5 MB | **16** | memory-bound | memory-bound | 11.3 µs (bytes) |

So the two shapes ask different questions. Prefix: how close do we get to peak **TFLOP/s**? Suffix: how
close to peak **GB/s**? The suffix is the memory bottleneck: π0.5 runs its 18 action-expert layers 10
times per inference (once per denoising step), and each run has to stream all of those weights from HBM.

## RTX 3080 (Triton backend)

Device view, p50 over 100 calls, 2026-12-06, JAX 0.12.1, desktop apps open. Every config's output was
checked against the f32 reference before timing. The suffix is timed amortized: 16 independent matmuls
per timed call (128 MB of weights, far more than the 5 MB L2), time ÷ 16.

| Shape | Best block | Ours p50 | XLA `jnp.dot` p50 | Ours: % of peak | XLA: % of peak | Ours: % of XLA speed | Ours ÷ ideal |
|---|---|---|---|---|---|---|---|
| prefix_mlp | bm=128 bn=128 bk=32, 4 warps | 1335 µs | 1219 µs | 82.5% of FLOP/s | 90.3% of FLOP/s | **91%** | 1.21× |
| suffix_mlp | bm=16 bn=64 bk=32, 4 warps | 18.6 µs | 18.4 µs | 60.5% of GB/s | 61.0% of GB/s | **99%** | 1.64× |

### Prefix (compute-bound): 91% of XLA

> **Caveat:** these prefix numbers (3080 and TPU) were measured before a harness fix. The timed function
> converted outputs to f32; XLA folded that convert into its own gemm, while our kernel paid a separate
> pass over the 968×16384 output (~0.06–0.1 ms). So "91% / 88% of XLA" understates Pallas. Re-run pending
> (the 3080 was shared with other apps and has faulty VRAM; the TPU needs the next Colab session).

Sweep highlights (one axis at a time, from bm=64 bn=128 bk=32):

| Change | p50 µs | Why |
|---|---|---|
| bm 16 → 32 → 64 → 128 | 2489 → 1524 → 1340 → 1339 | A taller tile reuses each loaded B slice for more rows: more FLOPs per byte loaded into the SM |
| bn 32 → 64 → 128 | 1534 → 1355 → 1335 | Same reuse argument, for A slices |
| **bn = 256 (with bm = 128)** | **13,184 (10× slower)** | The f32 accumulator is 128×256 = 32,768 values = 256 per thread: more than a thread's 255 registers, so it spills to local memory (HBM). Same register wall as Lab 1's big blocks |
| bk = 128 | failed | Triton's 3-stage pipeline buffers wanted 128 KB of shared memory; an SM has 99 KB |
| num_warps 8 | 1408 | No gain: 4 warps already keep the tensor cores busy for this tile |

The remaining 9% gap to XLA: XLA's autotuner tries many more configs (tile shapes, pipeline stages,
split-K, swizzled program order for better L2 reuse) and picks the best. Our sweep tries ~12.

### Suffix (memory-bound): as fast as XLA, at 61% of peak bandwidth

All configs land within ~15% of each other (18.6–21.4 µs). The tile hardly matters, because the work is
"read 8 MB of weights once", and any reasonable tile does that.

Why 61% of peak here, versus 77% for Lab 1's elementwise kernel? **Too little parallelism.** With
bn = 64 there are only 4096 / 64 = 64 programs, fewer than the 3080's 68 SMs, and each one walks down
all of K by itself. Lab 1 had hundreds of thousands of programs, so the memory system always had plenty
of requests in flight. Here each SM streams one narrow column strip of weights, and the HBM pipe isn't
kept full. The usual fix is **split-K**: also split the K dimension across programs, so 4× more programs
each read a quarter of K, then add the partial results. Not done here; it's a candidate technique for
Phase 3's suffix matmuls.

### A benchmarking trap we fell into (and fixed)

The first suffix run showed our kernel **2.4× faster** than XLA. That was wrong. All 16 timed matmuls
shared one input `a`, and XLA's *dot merger* optimisation combined them into one big matmul by first
copying the 16 weight matrices into a single `bf16[1024, 32768]` array (visible in the compiled HLO).
That copy reads and writes 128 MB, so the XLA timing included ~3× the necessary memory traffic. A Pallas
kernel is opaque to XLA, so ours was never merged. The harness now gives each matmul its own input
(also more realistic: each layer sees different activations), and
`test_amortized_xla_baseline_is_not_merged` checks the compiled HLO contains no `concatenate`.

Lesson for Phase 3: when a kernel "beats XLA" by a lot, look at what XLA compiled before believing it.

### What this says about Phase 1's suffix gap

Phase 1 measured openpi's denoising step at **4.08 ms vs ~0.8 ms ideal (5.1×)** on the 3080. A single
suffix-sized matmul, fed sensibly, runs at **1.6×** its ideal, in our kernel and in XLA alike. So the
matmuls themselves aren't where most of the 5× goes. The rest is around them: the weight slicing copies
(B8, ~22% of time in the Phase 1 traces) and the many small ops per layer. That's what Phase 3's E1
targets first.

## TPU v5e (Mosaic backend)

Colab TPU v5e-1 (`TPU v5 lite`), JAX 0.12.1, device view, p50 over 100 calls, 2026-12-07. Raw results:
[results/phase2/tpu-v5-lite-lab2-matmul-sweep.json](../../results/phase2/tpu-v5-lite-lab2-matmul-sweep.json).
All real-shape TPU tests passed on the chip (the kernel compiled with Mosaic and matched the reference),
as did the interpret-mode tests once the CPU was visible to JAX.

| Shape | Best block | Ours p50 | XLA p50 | Ours: % of peak | XLA: % of peak | Ours: % of XLA speed | Ours ÷ ideal |
|---|---|---|---|---|---|---|---|
| prefix_mlp | bm=512 bn=1024 bk=2048 | 686 µs | 603 µs | 48.1% of FLOP/s | 54.7% of FLOP/s | **88%** | 2.08× |
| suffix_mlp | bm=16 bn=1024 bk=1024 | 23.9 µs | 26.8 µs | 43.7% of GB/s | 38.9% of GB/s | **112%** | 2.30× |

Ideals: prefix 330 µs (FLOPs at 197 TFLOP/s), suffix 10.4 µs (bytes at 819 GB/s).

### Prefix: bigger tiles, fewer steps

Every axis preferred the largest value that compiled: bm 128 → 512 took 1317 → 773 µs, bn up to 1024 and
bk up to 2048 (= all of K, so the reduction axis has a single step) brought it to 686 µs. Same story as
Lab 1: one TensorCore walks the grid step by step, and every step costs time, so fewer, bigger steps win
as long as they fit in VMEM. Bigger tiles also give the 128×128 MXU long, uninterrupted runs.

Part of the gap to the ideal is the same ~0.19 ms fixed per-call cost measured in Lab 1's notes (the
prefix is timed one call at a time). Subtracting it, ours is ~0.5 ms and XLA ~0.41 ms. M = 968 is
padded to 1024 for bm = 512, 6% wasted rows. XLA's TPU matmul is very mature; matching 88% of it with
~12 configs is a reasonable outcome for a first kernel.

### Suffix: ours 12% faster than XLA, both far from the ideal

The best config takes the whole K (1024) in one block and splits N into four 1024-wide tiles: only
4 grid steps. The default (bn = bk = 512) has 16 steps and took 27.4 µs; the 12 fewer steps saved 3.5 µs,
close to what 0.22 µs per step predicts. That's the whole advantage over XLA here: fewer steps.

The timing is amortized over 16 matmuls per call, so the estimated ~0.19 ms fixed cost (Lab 1 notes;
an estimate from a two-point probe) adds ~12 µs to each matmul's 23.9 µs. Taking it out leaves ~12 µs per matmul, ≈ 1.15× the ideal, ≈ 700 GB/s. **The kernel
itself streams weights at close to the practical bandwidth; the measured number is mostly harness
overhead.** Confirming this needs on-device timings (profiler) or a much larger reps count, which is
worth building into the Phase 3 benchmark harness.

### What this means for Phase 3 on the TPU

- Phase 1's openpi denoising step on the v5e: 1.60 ms for ~0.62 GB of weights ≈ **390 GB/s**. That number
  is a difference of two runs, so the fixed per-call cost cancels out. Against an estimated practical
  ~700 GB/s (85% of peak; to confirm with `lab/probes/tpu_overhead.py`), **the suffix likely still wastes
  about 45% of its time**, without changing any numbers
  (no quantization). That is E1's target (B8: weight slicing, plus small ops between matmuls).
- Pallas TPU kernels for small-M matmuls should use few, large grid steps: full K in one block, wide N tiles.
- Kernel timings under ~1 ms need on-device measurement; the current harness overstates them by ~0.19 ms per call.
