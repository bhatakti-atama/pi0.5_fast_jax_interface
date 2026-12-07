# Lab 1 notes: tiled elementwise `gelu(x·scale + bias)`

Kernel: [kernel.py](kernel.py). Benchmark: [bench.py](bench.py). Raw results:
[results/phase2/nvidia-geforce-rtx-3080-lab1-gelu-sweep.json](../../results/phase2/nvidia-geforce-rtx-3080-lab1-gelu-sweep.json).

## Roofline (before timing anything)

`x` is 8192 × 8192 bf16 = 64M elements. Per element the kernel reads 2 bytes and writes 2 bytes, and does
~10 FLOPs (multiply, add, tanh-gelu).

| | Value |
|---|---|
| Bytes moved per call | 268 MB (+ 32 KB of scale/bias) |
| FLOPs per call | 0.67 GFLOP |
| Intensity | 2.5 FLOPs/byte |
| RTX 3080 ridge point | ~78 FLOPs/byte → **memory-bound** by a factor of ~30 |
| Ideal time on the 3080 | 268 MB ÷ 760 GB/s = **0.353 ms** |

So the only question is how close we get to 760 GB/s. Math is free here: that's why the kernel can afford
to compute in f32.

## RTX 3080 (Triton backend)

Device view, p50 over 100 calls, 2026-12-06, JAX 0.12.1. Desktop apps were open, so p99 is noisy.

**Result: best block (8, 256) at 588 GB/s = 77% of peak, 0.456 ms (1.29× the ideal).** DoD (≥ 70% of peak) met.
XLA's own fused version of the same jnp code: 548 GB/s (72%).

Rows sweep (columns fixed at 1024):

| Block | Elements / program | p50 ms | GB/s | % of peak |
|---|---|---|---|---|
| (1, 1024) | 1,024 | 0.474 | 567 | 74.5% |
| (2, 1024) | 2,048 | 0.474 | 566 | 74.5% |
| (4, 1024) | 4,096 | 0.485 | 554 | 72.9% |
| (8, 1024) | 8,192 | 0.466 | 576 | 75.8% |
| (16, 1024) | 16,384 | 0.582 | 461 | 60.7% |
| (32, 1024) | 32,768 | 0.880 | 305 | 40.1% |
| (64, 1024) and up | ≥ 65,536 | refused | | (spill registers; see `MAX_TRITON_BLOCK_ELEMS`) |

Columns sweep (rows fixed at 8):

| Block | Elements / program | p50 ms | GB/s | % of peak |
|---|---|---|---|---|
| (8, 32) | 256 | 0.747 | 359 | 47.3% |
| (8, 64) | 512 | 0.525 | 511 | 67.3% |
| (8, 128) | 1,024 | 0.479 | 560 | 73.7% |
| (8, 256) | 2,048 | 0.456 | 589 | 77.4% |
| (8, 512) | 4,096 | 0.500 | 537 | 70.7% |
| (8, 2048) | 16,384 | 0.597 | 449 | 59.1% |
| (8, 4096) | 32,768 | 0.730 | 368 | 48.4% |

**Noise:** running the same sweep twice moved individual p50s by up to ~10% (e.g. (8, 1024): 0.507 ms in
the first run, 0.466 ms in the second). So everything between 1K and 8K elements per program is a tie;
"(8, 256) is best" is within noise of (1, 1024) or (8, 128). Our kernel beating XLA by ~5–7% is also
about the size of the noise. The fair reading is "as fast as XLA", not "faster".

### Reading the curve

What matters is the number of **elements per program**, not the block's shape: (1, 1024) and (8, 128)
both have 1,024 elements and both run at ~74%. Each Triton program runs on one GPU thread block of
4 warps = 128 threads.

**Too small (256–512 elements, 2–4 per thread): slower.** Each program has fixed costs: being scheduled
onto an SM, computing its tile's addresses, loading its slice of `scale`/`bias`. With 8 × 32 blocks
there are 262,144 programs, each moving only 1 KB, so those fixed costs become a large share of the time.
Each thread also has only a couple of loads in flight at once, and HBM needs many requests in flight
to deliver full bandwidth (primer §2.1: the warehouse is far away, so you want many trucks on the road
at once).

**Sweet spot (1K–8K elements, 8–64 per thread).** Enough work per program to amortise the fixed costs,
and small enough that many programs fit on each SM at once, so the memory system always has plenty of
outstanding requests.

**Too large (16K+ elements, 128+ per thread): slower, then wrong.** Triton holds a program's whole tile in
registers. At 32,768 elements that's 256 f32 values per thread, more than the 255 registers a thread can
have, so values spill to "local memory" (which is really HBM: extra traffic on the very resource we're
short of). Big register use also means fewer programs fit on an SM at once, so fewer memory requests are
in flight. Compile time grows too: 0.25 s at (8, 1024), 32 s at (256, 1024).

### Why XLA is already this good

XLA fuses `x * scale + bias → gelu → cast` into one kernel by itself (primer §3.2): it reads `x` once and
writes the output once, which is the same plan as ours. For a simple elementwise chain, a hand-written
kernel doesn't beat XLA. What the lab teaches is the tiling, the grid and the bandwidth curve. That pays
off later in places XLA does *not* fuse well, such as the weight-slicing copies found in Phase 1 (B8).

### Faulty VRAM on this RTX 3080 (and how it was misread at first)

Early runs gave a few hundred wrong values out of 64M, at random positions, and failures depended on which
kernels had run earlier in the same process. Unrelated XLA computations afterwards were sometimes wrong too.

**First (wrong) diagnosis: a Triton bug.** Failures clustered around large blocks, reproduced under openpi's
JAX 0.5.3 as well, and XLA's matmul autotuner reported a *redzone mismatch* (guard bytes around a buffer
changed `ff` → `5d`) at the **same address, offset and byte in three separate processes**. I took that
determinism as proof of software writing out of bounds, and added a block-size limit.

**What it really was: bad memory cells on this card.** A later plain-XLA probe (no Pallas at all) hit the
same `ff` → `5d` corruption. A pattern test then wrote known bytes over 6 GiB of VRAM from JAX:

| Pattern written | Bad bytes | Read back as |
|---|---|---|
| `0xFF` | 3,284 | `0x5d`, `0x55` |
| `0xAA` | 1,636 | `0x08` |
| `0x55` | 1,648 | `0x05`, `0x01` |
| `0x00` | 0 | |

Some bits stick at 0, at fixed positions. `memtest_vulkan` confirmed it: hundreds of errors on every pass.
The "deterministic address" was a fixed bad cell plus an allocator that lays memory out the same way every
run. Big blocks only mattered because bigger runs touch more memory and so land on bad cells more often.

**Lessons:**
- Deterministic corruption doesn't rule out hardware: a fixed bad cell is deterministic too.
- A pattern test (write known bytes, read back) settles the question in a minute; run it early next time.
- Checking every config's output before timing it (`kbench.sweep(check=...)`) is what kept wrong numbers
  out of the results. The 3080 timings recorded here all passed that check, but **this card can't be
  trusted for correctness**; use the TPU (or a healthy GPU) for that.

The 32,768-element block limit stays, for a different reason: larger blocks only got slower in the sweep
(register spills) and compile very slowly. The Pallas Triton backend is deprecated in JAX 0.12, and its
replacement (Mosaic GPU) needs a Hopper GPU or newer.

## TPU v5e (Mosaic backend)

Colab TPU v5e-1 (`TPU v5 lite`), JAX 0.12.1, device view, p50 over 100 calls, 2026-12-07. Raw results:
[results/phase2/tpu-v5-lite-lab1-gelu-sweep.json](../../results/phase2/tpu-v5-lite-lab1-gelu-sweep.json).
Ideal: 268 MB ÷ 819 GB/s = 0.328 ms.

**Result: best block (512, 1024) at 0.646 ms, 416 GB/s = 51% of peak (1.97× the ideal).** XLA: 0.659 ms,
407 GB/s. Same as XLA, again. Most of the gap to the ideal is a fixed per-call cost, not the kernel (see below).

| Block | Grid steps | p50 ms | GB/s | % of peak |
|---|---|---|---|---|
| (16, 1024) | 4,096 | 1.545 | 174 | 21.2% |
| (32, 1024) | 2,048 | 1.174 | 229 | 27.9% |
| (64, 1024) | 1,024 | 0.901 | 298 | 36.4% |
| (128, 1024) | 512 | 0.735 | 365 | 44.6% |
| (256, 1024) | 256 | 0.657 | 409 | 49.9% |
| **(512, 1024)** | 128 | **0.646** | **416** | **50.8%** |
| (1024, 1024) | 64 | 0.651 | 412 | 50.3% |
| (512, 128) | 1,024 | 0.955 | 281 | 34.3% |
| (512, 512) | 256 | 0.681 | 394 | 48.1% |
| (512, 2048) | 64 | 0.658 | 408 | 49.8% |
| (512, 4096), (512, 8192) | | failed | | VMEM out of memory at compile time |

(Blocks under 16 rows or 128 columns were skipped: they're smaller than one bf16 TPU tile.)

### Reading the TPU curve: the opposite of the GPU

On the 3080, *small* blocks won. On the TPU, **bigger blocks win until they stop fitting in VMEM.** The
reason is how the two chips run a grid:

- A GPU launches all programs at once across its 68 SMs. More programs means more parallelism.
- A TPU v5e has one TensorCore, and it walks through the grid **one step at a time** (Pallas overlaps the
  next block's copy with this block's compute: double buffering). Each step has a fixed cost. From the
  rows sweep: going from 4,096 steps to 64 steps saved 0.89 ms, about **0.22 µs per grid step**. With
  small blocks that per-step cost dominates; with big blocks it disappears.

**Too large fails:** a (512, 4096) block is 4 MiB of bf16. Input and output, each double-buffered, need
16 MiB, which is over the scoped VMEM limit Mosaic uses by default (the `pallas-kernel` skill's
`tpu-tips.md` covers raising it). The compiler refuses rather than producing something slow.

### Why 51% of peak isn't the memory's real limit

A follow-up probe on the same Colab TPU (plain XLA, no Pallas) timed the same kind of single calls:

| Operation | Data | p50 | GB/s |
|---|---|---|---|
| `x + s` (read + write) | 268 MB | 0.638 ms | 421 |
| column sums (read only) | 128 MiB | 0.383 ms | 350 |
| column sums (read only) | 256 MiB | 0.575 ms | 467 |
| `(16×8192) @ (8192×8192)` (reads the weight) | 128 MiB | 0.389 ms | 345 |

Doubling the data read (128 → 256 MiB) added only 0.192 ms. So the extra data streamed at about
**700 GB/s (85% of peak)**, and every call pays about **0.19 ms of fixed cost** (launching the TPU program
and waiting for the result; Phase 1 saw the same effect at full-model scale, ~1.1 ms outside the program).
That's an estimate from two points (an interactive probe, not a saved result; the script is now
`lab/probes/tpu_overhead.py`), but it explains the "ceiling": with 0.19 ms subtracted, our best
Lab 1 kernel would be at ~0.46 ms ≈ 590 GB/s, ~72% of peak.

**Lesson for measuring kernels on TPU:** a single blocked call of a sub-millisecond kernel mostly measures
fixed overhead. Use the difference of two sizes (as the probe did), many reps per timed call, or the
profiler's on-device times. Phase 1's per-step number came from a difference (t10 − t1), so it is not
affected.
