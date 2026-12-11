# Study notes: everything built and measured so far

As of 2026-12-11: Phases 1 and 2 done, Phase 3 through E9 (the 30 ms target is met). These notes tell the whole story in order:
what the problem is, how we measure, what each phase did, what we found, and why each decision was made.
They're meant to be read start to finish once, then used as a reference.

**How these notes relate to the other docs.** The [primer](primer.md) is the textbook (concepts, hardware,
glossary). The results docs ([phase1-baseline.md](phase1-baseline.md), [phase2-lab.md](phase2-lab.md),
[phase3-results.md](phase3-results.md)) are lab reports with every number. These notes are the study guide
that connects them: each section explains the idea, works through the numbers, points to the code, and ends
with questions to check yourself (answers are in Part 9).

**Suggested pace:** one Part per session. Read the section, open the linked code, then try the questions
before looking at the answers.

---

## Contents

- [Part 0: The project on one page](#part-0-the-project-on-one-page)
- [Part 1: The background you need](#part-1-the-background-you-need)
- [Part 2: How we measure (and why it's done this way)](#part-2-how-we-measure-and-why-its-done-this-way)
- [Part 3: Phase 1, the baseline](#part-3-phase-1-the-baseline)
- [Part 4: Phase 2, the Pallas lab](#part-4-phase-2-the-pallas-lab)
- [Part 5: Phase 3, the engine (E0 → E9)](#part-5-phase-3-the-engine-e0--e9)
- [Part 6: Where the time goes now, and what's next](#part-6-where-the-time-goes-now-and-whats-next)
- [Part 7: Lessons, all phases](#part-7-lessons-all-phases)
- [Part 8: A reading plan for the code](#part-8-a-reading-plan-for-the-code)
- [Part 9: Answers to the self-check questions](#part-9-answers-to-the-self-check-questions)
- [Part 10: Terms introduced since the primer](#part-10-terms-introduced-since-the-primer)

---

## Part 0: The project on one page

**Goal.** Make π0.5, a robot "vision-language-action" model, answer as fast and as predictably as
possible on a Google TPU, one request at a time (batch size 1). A robot sends camera images, an
instruction and its joint state; the model returns the next chunk of actions.

**Target.** On a TPU v5e-1 with the `pi05_libero` config: device time p50 ≤ 30 ms and p99 ≤ 1.15 × p50,
using only changes that give the same answers as the original (within measured rounding noise).

**Ground rules (decided by you, spec §8):**
- Claude writes the code, you study it.
- No feature loss: every step keeps what the engine can do (e.g. 3 live cameras still work).
- Memory traffic first; quantization (fewer bits per weight) is deferred.
- Local machine: CPU-only checks. Real TPU work and all timing happen on Colab.

**The scoreboard** (TPU v5e, `pi05_libero`, device time p50):

```
openpi, stock (JAX 0.5.3)       52.7 ms  ████████████████████████████████████████████████████
E0  our engine, same math       43.2 ms  ███████████████████████████████████████████  (newer compiler)
E2  skip the empty camera       34.2 ms  ██████████████████████████████████  (−21%)
E3  trim the prompt padding     30.5 ms  ██████████████████████████████  (−11%)
target                          30.0 ms  ------------------------------|
E9  precompute adaRMS           26.8 ms  ███████████████████████████  (−12%)
ideal for E9's workload        ~20.7 ms  █████████████████████  (estimate)
```

Every step from E0 on passed the parity check on both CPU and TPU, for both configs (`pi05_libero` and
`pi05_droid`). Total so far: **−49% device time vs openpi**, with the same answers.

**Where it stands:** the target is met with 3.2 ms to spare (p99 27.05 ms = 1.01 × p50). Both the prefix and
the denoising steps are now ~1.3× their ideal, and the steps' biggest part (the MLP) reads its weights at the
chip's practical streaming rate. What's left without changing the answers is small (§6.5).

---

## Part 1: The background you need

This is a condensed version of the [primer](primer.md), with the project's real numbers filled in. If a
section feels thin, read the primer section named in its heading.

### 1.1 What the model does (primer §1.1, §1.5)

π0.5 has two networks:

| Part | What it does | Size | Runs |
|---|---|---|---|
| **SigLIP** (image encoder) | turns each 224×224 camera image into 256 tokens | ~0.4 B parameters, 27 layers | once per request |
| **Gemma 2B** (language model) | reads image tokens + prompt tokens together, builds the KV cache | ~2 B parameters, 18 layers | once per request |
| **Action expert** (`gemma_300m`) | turns random noise into actions, a little at a time | ~0.3 B parameters, 18 layers | 10 times per request |

SigLIP + Gemma 2B together are the **prefix** (runs once). The action expert's steps are the **suffix**
(runs 10 times).

One request for `pi05_libero`, with the engine as it is after E3:

```
 base camera  ─┐
 wrist camera ─┼─► SigLIP (one batched call) ─► 2 × 256 = 512 image tokens ─┐
 (3rd slot: config says absent → never computed)                            │
                                                                            ├─► 544 tokens ─► Gemma 2B ─► KV cache
 "put the bowl on the plate" ─► tokenizer ─► 14–21 real tokens ─► trimmed to 32 ┘     (18 layers)
                                                                                           │
 noise (10 × 32) ─► [ action expert: 10 tokens, attends to KV cache ─► velocity ] ×10 ─────┘
                                                                  │
                                         10 actions × 32 numbers (robot uses the first 7)
```

Things to know about this picture:

- **Tokens** are vectors. A word piece is one token. A 224×224 image cut into 14×14-pixel patches gives
  16 × 16 = 256 tokens.
- **The prompt is padded.** The tokenizer always produces 200 slots, with a mask saying which are real.
  libero's prompts use 14–21 of them; droid's use 48–57 (droid writes the robot's joint state into the prompt
  as numbers).
- **Action horizon.** libero outputs 10 actions per request and droid 15. (openpi's base π0.5 uses 50; the
  primer's diagram shows that.)
- **The KV cache.** In attention, each token produces a key (K) and a value (V). The prefix tokens don't
  change while the actions are being computed, so their K and V are computed once, stored, and read by
  every denoising step. That stored data is the KV cache.

### 1.2 Masks: the idea behind E2 and E3 (primer §1.3)

Every token has a **mask bit**: True means "real", False means "ignore me". In attention, each token
computes a score against every other token, the scores go through a softmax, and the result is a weighted
average. A masked token's score is set to a huge negative number before the softmax, so its weight comes
out as **exactly 0**.

That gives three facts used again and again in Phase 3:

1. **A masked token contributes nothing to any real token.** Its weight is exactly 0.
2. **A masked token doesn't move anyone's position.** Positions (fed to RoPE, the rotation that tells
   attention where a token is) are computed as `cumsum(mask) − 1`. A False adds 0, so the real tokens after
   it keep their positions. (Padding sits at the end anyway.)
3. **The denoising steps never read masked prefix tokens.** They see the prefix only through its mask.

**So removing masked tokens changes only the matrix shapes, not the math.** That's why E2 (empty camera,
256 masked tokens) and E3 (prompt padding, up to ~180 masked tokens) are lossless. The only differences are
in the last bits of bf16 rounding, because a different matrix shape adds numbers in a different order.

Code: [engine/models/pi05/gemma.py:27-38](../engine/models/pi05/gemma.py#L27-L38) (`make_attn_mask`) and
[model.py:73-80](../engine/models/pi05/model.py#L73-L80) (`compute_prefix`, positions from `cumsum`).

### 1.3 Flow matching: why there are 10 steps (primer §1.4)

The action expert doesn't produce actions in one go. It starts from random noise shaped like an action
chunk and asks, 10 times, "which direction gets me closer to real actions?". The answer is a **velocity**,
and each step moves the noisy chunk a tenth of the way: `x ← x + dt · v` with `dt = −0.1`.

Code: [model.py:130-153](../engine/models/pi05/model.py#L130-L153) (`sample_actions`). The loop is a
`jax.lax.while_loop`, like openpi's.

**Why this matters for speed:** each step is a full pass of the 300M-parameter action expert over only 10
tokens. That's very little math per weight, so the step's time is set by how fast the weights can be read
(next section).

### 1.4 The hardware: warehouse, workbench, hands (primer §2.1, §2.2)

- **HBM** (the warehouse): 16 GB on the v5e, where the weights live. Reading from it runs at up to
  819 GB/s.
- **VMEM** (the workbench): small and fast, next to the compute units.
- **MXU** (the hands): the matrix-multiply units, 197 TFLOP/s in bf16 on the v5e.

Every operation needs some math (FLOPs) and some reading (bytes). Whichever takes longer sets the time:

```
time ≈ max( FLOPs / 197 TFLOP/s ,  bytes / 819 GB/s )
```

**Rule of thumb:** a matmul over T tokens with a weight matrix of P parameters does `2·P·T` FLOPs and reads
`2·P` bytes (bf16 = 2 bytes). FLOPs per byte = **T, the number of tokens**. The v5e's "ridge point" is
197e12 / 819e9 ≈ 240 FLOPs per byte. So:

- **Prefix: 544 tokens > 240 → compute-bound.** Fewer tokens means proportionally less time.
- **Denoising step: 10 tokens ≪ 240 → memory-bound.** The time is the time to read the weights, no matter
  how few tokens there are.

**Worked example: the prefix ideal after E3.**
- SigLIP: 2 × 0.4 B × 512 tokens ≈ 0.41 TFLOP.
- Gemma 2B: 2 × 2 B × 544 tokens ≈ 2.15 TFLOP.
- Total ≈ 2.56 TFLOP ÷ 197 TFLOP/s ≈ **13 ms**. Measured: 16.7 ms (1.29×).

**Worked example: one denoising step.**
- Weights to read: ~0.31 B parameters × 2 bytes ≈ 0.62 GB.
- Ideal: 0.62 GB ÷ 819 GB/s ≈ **0.76 ms**. Measured: 1.377 ms, so the step reads at
  0.62 / 1.377 ms ≈ **450 GB/s, about 55% of peak**.
- *Corrected 2026-12-11 (§6.4):* the step really reads ~0.87 GB (the adaRMS kernels were missing), and the
  trace shows it moving 0.90 GB at **~660 GB/s**. Ideal ≈ 1.06 ms, measured ÷ ideal ≈ 1.29×.

### 1.5 JAX, XLA, compiling (primer §3.1, §3.2)

- **`jax.jit(f)`** compiles `f` into one program for the TPU. The first call **traces** the function (runs
  the Python with placeholder values to record the operations), then XLA compiles the recording. That takes
  ~3.3 s for π0.5 on the v5e.
- **One program per input shape.** The compiled program is specialized to exact array shapes and dtypes. A
  new shape means a new trace and compile. That's why openpi pads every prompt to 200: one shape, one
  compile. And it's why E3 uses a few fixed lengths ("buckets") rather than each prompt's exact length.
- **Async dispatch.** A jitted call returns as soon as the work is queued. To time it you must wait for the
  result (`block_until_ready`), or you measure Python, not the TPU.
- **XLA fusion.** XLA merges neighbouring operations into one kernel so intermediate results stay on the
  workbench. Kernel names in a trace (`fusion`, `bitcast_add_fusion`, `dynamic-slice_bitcast_fusion`) are
  named after the operations fused inside them.

### 1.6 Pallas (primer §3.3)

Pallas is how you write your own kernel in JAX: you cut the work into tiles (the **grid**), say which tile
of each array each grid step sees (the **BlockSpec**), and write what happens to one tile. On the TPU it
compiles through Mosaic; on a CPU it can run in **interpret mode** for correctness checks. Phase 2 used it;
Phase 3 hasn't needed it yet.

**Check yourself (answers in Part 9):**
1. Why does halving the action horizon (10 → 5 actions) barely change a denoising step's time on the TPU?
2. A masked prompt token sits at position 150 of 200. Why does removing it not change the position of any
   real token?
3. Why can't the engine just cut each prompt to its exact length?

---

## Part 2: How we measure (and why it's done this way)

Most of the project's discipline lives here. The rules come from the `benchmark` skill and spec §6.

### 2.1 Two views of latency

| View | What's inside the timer | Used for |
|---|---|---|
| **Device** | only the compiled program running on the TPU; inputs already on the device | comparing engine changes |
| **End-to-end** | numpy observation in → numpy robot actions out, including preprocessing and copies | what a robot actually waits for |

After E3 (libero): device 30.5 ms, end-to-end 33.3 ms. The ~2.8 ms difference is host work (resize,
normalize, tokenize) plus moving data to and from the TPU.

### 2.2 The timing protocol

From [reference/benchlib.py](../reference/benchlib.py) (`time_calls`) and
[engine/bench/bench_engine.py](../engine/bench/bench_engine.py):

1. **Compile first.** Since E3: `engine.warmup()` compiles every program. Before: the first call compiled,
   and was timed separately.
2. **5 warmup calls**, not timed.
3. **200 timed calls**, each waiting for the TPU to finish.
4. Report **p50** (median, the typical case) and **p99** (1 in 100 calls is slower, the bad case a robot
   will see).

**The stage split.** One run with 10 denoising steps and one with 1 step give two equations:

```
t10 = prefix + 10 · step
t1  = prefix +  1 · step
→ step = (t10 − t1) / 9,   prefix = t1 − step
```

E3 libero: t10 = 30.50, t1 ≈ 18.1 → step = 1.377 ms, prefix = 16.73 ms. Code:
[reference/benchlib.py:72-80](../reference/benchlib.py#L72-L80).

### 2.3 Profiling (traces)

`jax.profiler` records every kernel the TPU ran and for how long. A summary groups kernels by family and
reports ms per call. It answers "where does the time go?" and "is the device ever idle?". Since E0 the
answer to the second question has been "no": idle time is ~0.001 ms per call. So **all remaining time is
the model's own work**, and the only ways to go faster are doing less work or doing it more efficiently.

The trace reads ~0.4–0.5 ms lower than the benchmark because it measures only the program run, not
launching it and collecting the result. The benchmark is the official number.

Code: [engine/bench/trace_engine.py](../engine/bench/trace_engine.py).

### 2.4 Parity: "the same answers"

Every engine step must give the same actions as openpi. But "the same" can't mean bit-identical: bf16 keeps
only about 3 significant digits, so a different order of additions changes the last digit, and 10 denoising
steps amplify that.

How the rule works:

1. **Fixtures.** 32 recorded requests (real LIBERO camera frames, prompts, fixed noise) and openpi's
   actions for each, saved to disk ([reference/fixtures.py](../reference/fixtures.py)).
2. **Two distances**, computed per fixture in robot-action units ([reference/metrics.py](../reference/metrics.py)):
   - **max_abs**: the single worst value difference (one bad joint shows up here);
   - **rel_l2**: the size of the whole difference vector ÷ the size of the reference (overall drift).
3. **The noise floor.** openpi on the CPU vs openpi on the TPU, same inputs, same noise. Two correct runs of
   the same model differ by this much, purely from rounding. libero: max_abs 0.0133, rel_l2 0.0087. droid:
   0.254, 0.024.
4. **The rule:** the engine's worst max_abs and worst rel_l2 over all 32 fixtures must both stay under the
   floor, on the same device type as the fixtures. The tolerance is never loosened to make a step pass.

Results are reported as "share of floor": E3 on TPU is 69% / 45% (libero) and 69% / 53% (droid).

**Why droid has a bigger floor.** droid's action values are larger and its outputs are more sensitive: two
correct runs of openpi itself on droid differ ~10× more than on libero. That's a property of the model on
these inputs, not a bug.

### 2.5 Comparing changes fairly (benchmark rule 7)

- **Change one thing at a time,** and compare against the step before it.
- **Same session, baseline first and last.** The sweep ([engine/bench/sweep.py](../engine/bench/sweep.py))
  loads the checkpoint once and runs, e.g., `e2`, `e3`, `e2` again. The gap between the two `e2` runs is
  this session's noise (0.013 ms for libero in E3). A gain smaller than that isn't a gain.
- **Variants stay runnable.** Every optimization is a switch in `EngineOptions`
  ([options.py](../engine/models/pi05/options.py)), so `--variant e0` still reproduces E0 exactly.

### 2.6 The workflow: CPU locally, TPU on Colab

- **Locally (CPU):** unit tests on a tiny random-weight model (seconds); parity on the real checkpoints
  (minutes); and **cross-lowering**: compiling the full-size model *for a TPU* from shapes alone, without a
  TPU, to catch shape and dtype mistakes before Colab ([engine/tools/precheck_tpu.py](../engine/tools/precheck_tpu.py)).
- **On Colab (TPU):** one script per step (e.g. `engine/colab/run_e3_tpu.sh`) runs the TPU tests, the sweep,
  parity, two benchmarks and a trace, and copies results to Drive after each step.
- **Before every TPU run:** a whole-branch review. It has caught a real problem before every Colab session
  so far (droid scored against libero's ideal; a "cold" cache that was really warm).

**Check yourself:**
4. openpi's own timer reported 0.25 ms for an inference that takes 52.7 ms on the TPU. What was it measuring?
5. Why is the noise floor measured CPU vs TPU, rather than TPU vs TPU?
6. In the E3 sweep, `e2` gave 34.29 ms and `e2` again 34.28 ms. What does that tell you about the 3.8 ms gain?

---

## Part 3: Phase 1, the baseline

Details: [phase1-baseline.md](phase1-baseline.md). Code: [reference/](../reference/).

### 3.1 What we did

Ran stock openpi π0.5 (JAX 0.5.3) on the RTX 3080 and a Colab TPU v5e, with the protocol above. Recorded the
fixtures, timed both configs, traced them, and measured the noise floor.

### 3.2 What we found

| (`pi05_libero`) | RTX 3080 | TPU v5e | v5e ideal |
|---|---|---|---|
| Device p50 / p99 | 161.4 / 168.3 ms | 52.7 / 53.1 ms | ~31 ms |
| Prefix | 120.6 ms | 36.7 ms | ~23 ms |
| Per denoising step | 4.08 ms | 1.60 ms | ~0.78 ms |
| End-to-end p50 | 166.8 ms | 61.7 ms | |
| First call (compile) | 15.3 s | 4.2 s | |

Key findings:

1. **The TPU is 3× faster and far steadier** (p99 only 0.4 ms above p50, vs 6.9 ms on the 3080).
2. **The target was below the ideal.** 30 ms < ~31 ms, so removing overhead alone could never reach it. The
   engine would have to *do less work* (skip the blank camera, trim the padding) as well as waste less.
3. **`dynamic-slice` took 22.5% of TPU time** (11.6 ms over 558 kernels). Hypothesis: openpi stores the 18
   layers' weights stacked in one array, and the loop over layers copies each layer's slice out before
   using it, so weights are read twice. This became bottleneck **B8**.
4. **openpi's `infer_ms` timer undercounts** (B7): it stops before the TPU finishes.
5. **The per-step time doesn't depend on action count** (10 vs 15 actions: same time), as expected for a
   memory-bound step.
6. **The 3080 had faulty VRAM** (found in Phase 2). Its numbers are timing-only. The noise floor was later
   re-measured CPU vs TPU on healthy hardware.

### 3.3 The bottleneck map (spec §4.3)

The list every later step points back to:

| | Bottleneck | Kind | Fix | Status |
|---|---|---|---|---|
| B1 | Blank camera slot still runs through SigLIP and adds 256 tokens | wasted compute | skip slots the config marks absent | **E2: done** |
| B2 | Prompt always padded to 200 tokens | wasted compute | length buckets, each precompiled | **E3: done** |
| B3 | Action expert re-reads ~0.62 GB of weights on each of 10 steps (~0.87 GB with the adaRMS kernels, §6.4) | memory bandwidth | INT8/INT4 weights (W8A16/W4A16) | deferred (quantization) |
| B4 | 10 sequential denoising steps | serial latency | fewer steps (lossy) | not started |
| B5 | `while_loop` with a float condition | overhead | fixed-trip loop | dropped: costs 0.05 ms |
| B6 | Prefix compute-bound on bf16 MXUs | compute | INT8 activations (W8A8) | deferred (quantization) |
| B7 | openpi's timer doesn't wait for the device | measurement | our harness blocks | done in Phase 1 |
| B8 | Per-layer weight slicing, 22.5% of time | wasted memory traffic | per-layer weights | gone: the newer compiler fixed it |

**Check yourself:**
7. Why could removing overhead alone never reach 30 ms?
8. The 3080 spent ~75% of its time in the prefix, the TPU ~70%. Why did the project still treat the
   suffix as important for the TPU?

---

## Part 4: Phase 2, the Pallas lab

Details: [phase2-lab.md](phase2-lab.md), [lab/lab1_elementwise/NOTES.md](../lab/lab1_elementwise/NOTES.md),
[lab/lab2_matmul/NOTES.md](../lab/lab2_matmul/NOTES.md).

### 4.1 What we did

Two practice kernels, each written in Pallas, checked against a reference, swept over tile sizes, and timed
on the 3080 (Triton backend) and the v5e (Mosaic backend):

- **Lab 1:** an elementwise `gelu(x · scale + bias)`. Pure memory streaming: read, compute, write.
- **Lab 2:** a tiled matmul at the model's real shapes: a prefix-like one (968 × 2048 × 16384,
  compute-bound) and a suffix-like one (16 × 1024 × 4096, memory-bound).
- **Lab 3** (quantized matmul) was deferred when you chose to attack memory traffic first.

Code to read: [lab/lab1_elementwise/kernel.py](../lab/lab1_elementwise/kernel.py) (grid and BlockSpec, very
commented), [lab/lab2_matmul/matmul_tpu.py](../lab/lab2_matmul/matmul_tpu.py) (tiles of A and B, an
accumulator on the workbench, a K loop).

### 4.2 Results

| | RTX 3080 | TPU v5e |
|---|---|---|
| Lab 1 best | 77% of peak bandwidth (XLA 72%) | 51% (XLA 50%), mostly fixed per-call cost |
| Lab 2 prefix matmul | 91% of XLA's speed | 88% of XLA's speed |
| Lab 2 suffix matmul | 99% of XLA's speed | 112% of XLA's speed |

### 4.3 What it taught us

1. **Tile size follows the hardware.** GPUs liked small tiles (many programs in flight); the TPU liked big
   tiles (one core walks the grid step by step, ~0.22 µs per step), until a tile no longer fits in VMEM.
2. **Every TPU call has a fixed cost of ~0.19 ms** to launch and collect. Sub-millisecond kernels must be
   timed as differences between sizes, or with the profiler, never as single calls.
3. **The v5e streams extra bytes at ~700 GB/s** (85% of peak) in practice. That's the realistic ceiling for
   the denoising step, which reaches ~450 GB/s today.
4. **XLA is hard to beat on standard operations.** Hand-written kernels pay off only where XLA does
   something wasteful. So look for waste first, in the trace and the compiled program.
5. **When a kernel beats XLA by a lot, read the compiled program.** A 2.4× "win" on the 3080 was really XLA
   merging the benchmark's 16 matmuls by copying 128 MB of weights. Fixed and pinned by a test.
6. **Random wrong results can be hardware.** The 3080's errors looked like a Triton bug for a day; a pattern
   test and `memtest_vulkan` showed bits stuck at 0 in its memory. Checking outputs before timing kept every
   wrong number out of the results.

**Check yourself:**
9. Lab 1 on the TPU reached only 51% of peak bandwidth. Why doesn't that mean the TPU streams slowly?
10. Why did the TPU prefer large tiles when the GPU preferred small ones?

---

## Part 5: Phase 3, the engine (E0 → E9)

Details: [phase3-results.md](phase3-results.md). Plans with task-by-task notes are in
[superpowers/plans/](superpowers/plans/).

### 5.1 How the engine is built

The engine is a separate package on current JAX (0.12.1). It **never imports openpi**: it reads openpi's
checkpoint files directly and re-implements the math. Files, in the order data flows through them:

| File | What it does |
|---|---|
| [config.py](../engine/models/pi05/config.py) | All sizes and settings per config: widths, depths, `present_slots`, `token_buckets`; plus a `tiny` config for fast tests |
| [weights.py](../engine/models/pi05/weights.py) | Reads the checkpoint with orbax, casts float32 → bf16 on the host (12.4 GB → 6.2 GB), renames to short names |
| [preprocess.py](../engine/models/pi05/preprocess.py) | Host side, numpy: normalize the state, resize images, tokenize the prompt; afterwards un-normalize the actions |
| [siglip.py](../engine/models/pi05/siglip.py) | The image encoder |
| [gemma.py](../engine/models/pi05/gemma.py) | Masks, norms, RoPE, attention; `prefix_forward` (builds the KV cache) and `suffix_forward` (one action-expert pass) |
| [model.py](../engine/models/pi05/model.py) | Puts it together: `embed_prefix`, `compute_prefix`, `velocity`, `sample_actions` (the 10-step loop), `make_sample_fn` (the `jit`) |
| [options.py](../engine/models/pi05/options.py) | Each optimization as a switch; named variants `e0`, `e2`, `e3`, … |
| [buckets.py](../engine/models/pi05/buckets.py) | E3: choose a bucket, trim the padding (host side) |
| [engine.py](../engine/models/pi05/engine.py) | The public face: `load`, `warmup`, `device_call` (device view), `model_actions`, `infer` (end to end) |

The benchmark tools live in [engine/bench/](../engine/bench/): `bench_engine.py` (timing), `parity.py`,
`sweep.py` (several variants in one process), `trace_engine.py` (profiler).

### 5.2 E0: a parity engine (2026-12-07)

**What:** a lean π0.5 in plain JAX that does exactly openpi's math in exactly openpi's dtypes. On purpose it
kept openpi's structure, including its suspected waste (stacked layers, the `while_loop`, three separate
SigLIP calls, the blank camera), so later steps could remove each one and measure it.

**The hard part was the dtypes.** "Same math" means the same precision at every step: `(1 + scale)` computed
in bf16, attention scores in float32 and then cast down, some linear layers in float32 because their inputs
are float32. Each mismatch moved the error. Most of the work in a same-math rewrite is getting those right.

**Results (v5e):**

| | openpi | E0 |
|---|---|---|
| Device p50 | 52.7 ms | **43.2 ms** |
| Prefix / per step | 36.7 / 1.60 ms | 29.2 / 1.40 ms |
| End-to-end p50 | 61.7 ms | 45.9 ms |
| Parity (libero, TPU) | | 56% / 48% of floor, pass |

**The surprise:** E0 was supposed to match openpi's speed, and it came out 9.5 ms faster. Two things had
changed at once: the code (openpi → E0) and the compiler (JAX 0.5.3 → 0.12.1). So the gain can't be
credited to E0's code, and from here on every step is compared to the step before it, never to openpi.

### 5.3 The E0 trace: B8 was already gone, so E1 was folded in

Phase 1's biggest suspect was B8 (weight slicing, 11.6 ms). Before building E1 to fix it, we traced E0:

| | openpi (JAX 0.5.3) | E0 (JAX 0.12.1) |
|---|---|---|
| All `dynamic-slice` kernels | 11.6 ms (22.5%) | 1.25 ms (2.9%) |
| The weight slices themselves | 11.6 ms, 558 kernels | 0.04 ms |

**The newer compiler reads each layer's slice directly inside the kernel that uses it**, instead of copying
it first. That explains most of E0's surprise gain. The trace also showed no idle time and a `while` loop
costing 0.05 ms, so E1's other ideas (fixed-trip loop, per-layer weights) had at most ~1.3 ms left to win.

**Decision (yours, 2026-12-07):** fold E1's cheap items into E2 and drop the rest. **The lesson: trace
before you build.** One trace saved a whole step of work aimed at a problem that no longer existed.

### 5.4 E2: skip the empty camera (2026-12-08)

**The waste:** both configs fill only 2 of the 3 camera slots. openpi still sends slot 3 as a black image
with its mask off, runs it through SigLIP (27 layers), and adds its 256 masked tokens to Gemma's input.

**The fix:** `Pi05Config.present_slots = (0, 1)` says which slots a config ever fills. With
`skip_absent_slots`, the absent slot never enters the program: no SigLIP pass, no 256 tokens. Prefix:
968 → 712 tokens. Lossless for the reasons in §1.2.

**No feature loss:** a config that fills all 3 slots skips nothing. A present camera that drops out for one
request is still encoded and masked. An input that marks an absent slot present gets a clear error rather
than a silently ignored image.

**Also in E2** (from E1):
- **Batched SigLIP:** both images go through SigLIP in one call instead of one call each. SigLIP's weights
  are read once, and its matmuls get twice the rows.
- **Persistent compilation cache:** compiled programs are saved to disk, so a new process starts in ~0.3 s
  instead of ~3.3 s.

Code: [model.py:35-70](../engine/models/pi05/model.py#L35-L70) (`embed_prefix`).

**Results and the sweep (v5e, libero):**

| Variant | Device p50 | Gain |
|---|---|---|
| `e0` | 43.14 ms | |
| `skip_absent` only | 35.29 ms | −7.85 |
| `siglip_batched` only | 41.12 ms | −2.02 (twice the estimate) |
| **`e2`** (both) | **34.31 ms** | **−8.83 (−21%)** |

**The `skip_absent` droid failure.** Alone, `skip_absent` went just over droid's max_abs floor on one value
(0.278 vs 0.254). The shipped `e2`, which runs the same skip code, passed comfortably (46% / 60%). A wrong
skip would show up in `e2` too, so this was rounding landing on the wrong side of the line, on the most
sensitive config. The rule is applied to what ships; the failure was recorded, not hidden, and `skip_absent`
alone isn't signed off for droid.

### 5.5 E3: trim the prompt padding (2026-12-10)

**The waste:** every prompt is 200 tokens wide, but libero's are 14–21 real tokens. The rest are masked
padding that still goes through all 18 Gemma layers.

**Why not cut to the exact length?** Because of §1.5: each new length is a new compile (~3.3 s). A robot
would stall every time a prompt had a length it hadn't seen.

**The fix: buckets.** Pick a few fixed lengths: `token_buckets = (32, 64, 128, 200)`. Each request runs at
the smallest bucket that holds its real tokens. 4 lengths = 4 programs (× 2 step counts = 8), all compiled
at startup by `warmup()`. After that no request ever waits on a compile, whatever its length.

How a request flows ([engine.py:72-128](../engine/models/pi05/engine.py#L72-L128), [buckets.py](../engine/models/pi05/buckets.py)):

```
ModelInputs (tokens: 200, mask: 17 True then 183 False)
   │  real_length(mask) = 17        (refuses a mask with a gap: True after False)
   │  pick_bucket(17, (32,64,128,200)) = 32
   │  trim_to_bucket(inputs, 32)    (refuses if it would drop a real token)
   ▼
ModelInputs (tokens: 32, mask: 17 True then 15 False) ──► jit program compiled for length 32
```

All of this runs on the host in numpy, in microseconds. The bucket is a plain Python number, so it fixes the
input shape, and `jit` keeps one program per shape.

**Results (v5e):**

| | libero (bucket 32) | droid (bucket 64) |
|---|---|---|
| Prefix tokens | 712 → 544 | 712 → 576 |
| Device p50 / p99 | **30.50 / 30.90 ms** (E2 34.2) | **31.21 / 32.05 ms** (E2 34.2) |
| Prefix / per step | 16.73 / 1.377 ms | 17.42 / 1.380 ms |
| TPU parity | 69% / 45% of floor, pass | 69% / 53%, pass |
| Warmup (8 programs), cold / warm cache | 26.3 s / 2.4 s | 25.9 s / 2.3 s |

**The per-bucket table: what one prompt token costs.**

| Bucket | libero p50 |
|---|---|
| 32 | 30.47 ms |
| 64 | 31.15 ms |
| 128 | 32.65 ms |
| 200 | 34.29 ms (= E2 exactly) |

Each extra token costs **~0.022 ms (22 µs)**. Check it against the hardware: one token through Gemma 2B is
2 × 2 B ≈ 4 GFLOP, and 4 GFLOP ÷ 197 TFLOP/s ≈ 20 µs. So the prefix's matmuls run at ~90% of the TPU's
peak. The prefix is already efficient; the only way to make it faster is fewer tokens, which is what E2 and
E3 did.

Two more things the table proves:
- **Bucket 200 = E2 exactly** (34.29 vs 34.29 ms): the bucket machinery costs nothing on the device.
- **A finer grid isn't worth it:** a 24-token bucket for libero would save ~8 × 22 µs ≈ 0.2 ms.

**The target: missed by 0.5 ms.** p50 is 30.50 ms against ≤ 30. (p99 = 1.01 × p50, which meets that half.)
The trace shows 30.0 ms, but the trace leaves out the launch and collect cost; the benchmark is the rule.

**Check yourself:**
11. E2 at 34.2 ms and E3 at bucket 200 are both 34.29 ms. Why is that an important result, not a boring one?
12. droid's prompts are 48–57 tokens. If a droid prompt one day had 70 tokens, what would happen?
13. Why does `warmup()` work with dummy inputs (zero images, one real token) rather than real ones?
14. E3 made the prefix 3.8 ms faster but the denoising steps didn't change at all. Why?

### 5.6 E9: compute the adaRMS modulation once (2026-12-11)

**The waste** (found by the step breakdown, §6.4): in each of the 18 action-expert layers, both norms run a
small matmul, `cond [1, 1024] @ kernel [1024, 3072]`, to get that norm's scale, shift and gate. `cond`
comes only from the timestep `t`. And `t` is the same list for every request: 1.0, 0.9, …, 0.1 for 10
steps. So every request recomputed the same 10 × 37 vectors, reading 0.23 GB of kernels per step to do it.

**The fix:** compute them once per step count and pass the result in as a table.

```
before (every step):  cond(t) ──► 37 × [1024 × 3072] kernels ──► 37 modulations ──► norms
E9 (once, warmup):    for each t in time_schedule(10): the same ──► table [10, 18, 2, 3072] + [10, 3072]
E9 (every step k):    table[k] ──────────────────────────────────────► norms      (~0.23 MB read, not 0.23 GB)
```

How it's built ([model.py](../engine/models/pi05/model.py), [gemma.py](../engine/models/pi05/gemma.py)):
- `ada_rms_norm` was split into `ada_modulation` (the matmul) and `ada_rms_apply` (the normalize). The old
  path calls both; E9 calls the first ahead of time. Same code either way.
- `time_schedule(n)` replays the loop's float32 time: start at 1.0, add `dt` each step. For 10 steps the
  third time is **0.79999995, not 0.8**, because float32 can't hold 0.1 exactly and the errors add up. The
  table must use the times the loop really sees.
- `adarms_table` runs the same functions in the same shapes (a batch of 1, one layer's kernel at a time).
- The table is an **argument** of the compiled program, not a constant inside it: like the weights, it's
  data. So the compiled program doesn't depend on the weights, and the compile cache still works.
- The engine builds one table per step count on first use; `warmup()` builds them.

**Results (v5e):**

| | libero | droid |
|---|---|---|
| Device p50 / p99 | **26.79 / 27.05 ms** (E3 30.50) | **27.39 / 27.62 ms** (E3 31.21) |
| Per step | 1.377 → **1.001 ms** | 1.380 → **1.000 ms** |
| Prefix | 16.77 ms (unchanged) | 17.39 ms (unchanged) |
| TPU parity | 69% / 45% of floor (identical to E3) | 69% / 53% (identical to E3) |

**The target: met,** 26.79 ms against ≤ 30, with p99 at 1.01 × p50.

**What the trace says about one step now:** 0.674 GB at 679 GB/s in 0.993 ms. MLP 66% at 700 GB/s (the
practical limit), attention projections 30% at ~600 GB/s, everything else 4%. The adaRMS group went from
0.382 ms to 0.008 ms, a bit more than the 0.358 ms estimate, because the norm's own small ops also got
cheaper.

**Two tests worth reading** ([engine/tests/test_e9_model.py](../engine/tests/test_e9_model.py)):
- `test_e9_never_reads_adarms_kernels` fills the kernels with NaN. Any read would spread NaN into the
  actions; the actions come out unchanged.
- `test_time_schedule_matches_the_real_loop` records the times from a real `while_loop` and compares bit
  for bit, for 1–12, 20 and 50 steps.

**Check yourself:**
15. Why must `time_schedule` add float32 values one by one instead of using `np.linspace(1, 0.1, 10)`?
16. Why is the table an argument of the compiled program rather than a constant baked into it?
17. What does the NaN test prove that the parity test can't?
18. After E9, which group dominates a step, and how close is it to the 700 GB/s practical limit?

---

## Part 6: Where the time goes now, and what's next

### 6.1 The budget after E9 (libero, device)

| Stage | Measured | Ideal *(estimate)* | Measured ÷ ideal | Gap |
|---|---|---|---|---|
| Prefix (SigLIP + Gemma, 544 tokens) | 16.8 ms | ~13 ms | 1.29× | ~3.8 ms |
| 10 denoising steps (0.63 GB each) | 10.0 ms | ~7.7 ms | 1.29× (1.11× at 700 GB/s) | ~2.3 ms |
| Total | 26.8 ms | ~20.7 ms | 1.29× | ~6.1 ms |

Outside the device: end-to-end is 29.8 ms, so ~3.0 ms per request is host work (§2.1).

<details><summary>The budget after E3 (for comparison)</summary>


| Stage | Measured | Ideal *(estimate)* | Measured ÷ ideal | Gap |
|---|---|---|---|---|
| Prefix (SigLIP + Gemma, 544 tokens) | 16.7 ms | ~13 ms | 1.29× | ~3.7 ms |
| 10 denoising steps | 13.8 ms | ~7.8 ms | **1.77×** | **~6 ms** |
| Total | 30.5 ms | ~21 ms | 1.46× | ~9.5 ms |

*Corrected 2026-12-11 (§6.4):* with the adaRMS kernels counted, the steps' ideal is ~10.6 ms (1.31×) and the
total's ~23.6 ms (1.29×).

Inside the trace (10 steps, 30.0 ms): `fusion` kernels 23.2 ms (most of the matmuls), Gemma's 18 big prefix
matmuls (`bitcast_add_fusion`) 4.1 ms, SigLIP's 27 layers' fused adds (`add_add_fusion`, inferred from the
count) 1.65 ms, everything else small. No idle time.

</details>

### 6.2 How the story changed

```
              prefix            steps (×10)
openpi       36.7 ms ████████████████████  16.0 ms █████████
E0           29.2 ms ████████████████      14.0 ms ████████   compiler: B8 slicing gone
E2           20.5 ms ███████████           13.7 ms ████████   −256 image tokens, batched SigLIP
E3           16.7 ms █████████             13.8 ms ████████   −168 padding tokens
E9           16.8 ms █████████             10.0 ms ██████     −0.23 GB read per step
```

The prefix has shrunk by 54% since openpi, the steps by 38%. Until E9 the steps had barely moved; E9 was
the first change aimed at them, and it found its waste by counting bytes (§6.4), not by timing.

### 6.3 Next: the denoising step's memory bandwidth

> *Superseded 2026-12-11 by §6.4:* the step already streams at ~660 GB/s, and the "~4.9 ms" below doesn't hold.

Each step reads the action expert's ~0.62 GB of weights at ~450 GB/s. Phase 2 measured ~700 GB/s as what
this TPU can really stream. If a step reached that rate:

- per step: 0.62 GB ÷ 700 GB/s ≈ 0.89 ms instead of 1.377 ms;
- 10 steps: ~4.9 ms saved;
- libero: ~25–26 ms *(estimate)*, below the 30 ms target, with **unchanged numerics** (no quantization).

**First move: trace one step in detail.** Each step runs ~450 kernels. The question is whether the time goes
to the big matmuls reading weights slowly, or to the many small operations between them (norms, RoPE,
adaRMS gating, dtype conversions) that each pay a little. Only then decide whether the fix is restructuring
the JAX code, giving XLA a better shape, or a Pallas kernel (Phase 2's suffix matmul already reached 112% of
XLA's speed on the TPU).

Further out (from the roadmap, spec §7): E8 (attention review), and the deferred quantization steps (E4/E5
for the action expert, E7 for the prefix) if you ever bring them back. E6 (fewer denoising steps) changes the
answers and needs a task-level check.

### 6.4 The step breakdown: the step reads more, not slower (2026-12-11)

**What we did.** [engine/bench/step_breakdown.py](../engine/bench/step_breakdown.py) reads the E3 trace that
was already on disk. It finds the `while` op that runs once per denoising step (the scan over the 18 expert
layers), and adds up every op inside it by the `gemma.py` line that made it. Every TPU op in a trace records
its time and the bytes it moves (XLA's own count), so time ÷ bytes gives each line's streaming rate.

**What it found.**
- One step moves **0.90 GB at ~660 GB/s**. That's 94% of the ~700 GB/s your Phase 2 kernels reached.
- The "0.62 GB" budget missed the **adaRMS kernels**: two [1024, 3072] matrices per layer, 0.23 GB per step.
  They turn the time embedding into the scale, shift and gate of each norm.
- MLP 48% of the step, adaRMS 28%, attention projections 22%, everything else 2%.

**Why it matters.** "Stream the weights faster" could now win only ~1.3 ms. But the adaRMS output depends only
on the timestep `t`, and the `t` schedule (1.0, 0.9, …, 0.1) is the same for every request. If those values
were computed once at load, each step would skip 0.23 GB of reads: ~3.6 ms per inference *(estimate)*. That's
the open question in `docs/phase3-results.md` § "Denoising step breakdown". *E9 did it (§5.6): −3.7 ms.*

**Lesson.** For a memory-bound kernel, check **bytes** against a budget, not just time against an ideal. A
wrong byte count looks exactly like a slow kernel.

<details><summary>Check yourself: why is the adaRMS kernel [1024, 3072]?</summary>

The time embedding has 1024 values (the expert's width). The norm needs three vectors of that width: scale
and shift for the normalized tokens, and a gate for the layer's residual update. 3 × 1024 = 3072.
</details>

<details><summary>Check yourself: why can't the per-step time just be total time ÷ 10?</summary>

The total includes the prefix (SigLIP and Gemma), which runs once. The tool times only the ops inside the
step's own `while` runs. As a cross-check, the benchmark's split (10-step − 1-step) ÷ 9 gives 1.372 ms
against the tool's 1.366 ms.
</details>

### 6.5 After E9: what's left (2026-12-11)

Nothing big is left that keeps the answers identical:
- **The steps:** the MLP (two thirds of a step) already reads at 700 GB/s. Bringing the attention
  projections from ~600 to 700 GB/s would save ~0.4 ms per inference; the whole step at 700 GB/s, ~0.9 ms.
- **The prefix:** 1.29× its ideal, with each prompt token already costing about its arithmetic (§5.5).
- **The host:** ~3.0 ms per request between "numpy in" and "numpy out". Not part of the device target,
  but it's what the robot waits for, and now the largest lossless gap.
- **E8 (attention review):** attention over the KV cache is 1.6% of a step. Probably not worth doing.
- **Freeing the adaRMS kernels from device memory** (0.23 GB): possible for an E9-only engine.

The large wins left change the answers: quantizing the action expert (E4/E5) or fewer denoising steps
(E6). They stay deferred unless you decide otherwise.

---

## Part 7: Lessons, all phases

**Measuring**
1. **Wait for the device before stopping the timer.** openpi's own timer read 0.25 ms for a 52.7 ms
   inference.
2. **"Same answers" means "within measured rounding noise".** Measure the floor first (two correct runs of
   the reference), then never loosen it.
3. **Change one thing at a time; compare in one session, baseline first and last.** It gave error bars of
   0.002–0.04 ms against gains of 2–9 ms.
4. **Measure each part alone.** The E2 sweep showed batched SigLIP was worth twice the estimate, and caught
   a droid result a single run would have hidden.
5. **Measure the curve, not just the endpoint.** E3's per-bucket table turned "it's faster" into "22 µs per
   token, ~90% of peak".
6. **Report a target honestly.** 30.50 ms is not ≤ 30 ms, even when the trace says 30.0.

**Finding work to remove**
7. **Trace before you build.** The E0 trace showed B8 was already gone and saved E1 entirely.
8. **"Masked but still computed" is a reliable source of free wins.** The empty camera (E2) and the prompt
   padding (E3) were the same kind of waste, worth −21% and −11%.
9. **Batching beats looping on the TPU,** even when the math is identical (batched SigLIP, −2 ms).
10. **Fixed shapes are the price of compiled code.** Buckets plus warmup get almost all of the gain with no
    compile on the request path.

**Building**
11. **Matching a reference means matching its dtypes exactly.** That was most of E0's work.
12. **Test on the real checkpoints, not only on tiny random models.** droid's checkpoint names its weights
    differently, and only loading the real file showed it.
13. **Locating a bug and passing the gate are different checks.** Stage-by-stage comparisons find where a bug
    is; only the action-level check decides pass or fail.
14. **Keep every variant runnable.** E0 and E2 still reproduce their numbers, which makes every comparison
    trustworthy.
15. **Review the whole branch before each TPU session.** It has caught something every time.

**Hardware**
16. **The TPU is very steady:** p99 is 0.2–0.9 ms above p50 in every TPU run. For a robot, predictability is
    worth as much as speed.
17. **Weights are almost all of the memory** (6.7 GB of 16), so memory size isn't the limit at batch size 1;
    memory *speed* is.
18. **Random wrong results can be hardware.** Check outputs before timing, always.
19. **A newer compiler can be worth more than a week of code.** JAX 0.5.3 → 0.12.1 removed B8 for free.

**From E9**
20. **For memory-bound code, count bytes, not just milliseconds.** The step looked slow; it was reading a
    0.23 GB the estimate had missed. Removing it gave back 27% of the step.
21. **"The same for every request" is waste, like "masked".** Anything that depends only on settings (here
    the step count) can be computed once.
22. **Replay the computation exactly.** The table uses the loop's real float32 times (0.79999995) and the
    loop's own functions, and the parity numbers came out identical to E3's.
23. **Poison what must not be read.** The NaN-kernel test proves the program never touches the kernels,
    which a parity check can't.

---

## Part 8: A reading plan for the code

Read in this order. Each session takes about an hour.

**Session 1: the model, end to end**
1. [config.py](../engine/models/pi05/config.py): every number in one place.
2. [model.py](../engine/models/pi05/model.py): read `sample_actions` (line 130) first, then follow
   `compute_prefix` → `embed_prefix`, and `velocity` → `embed_suffix`.
3. [gemma.py](../engine/models/pi05/gemma.py): `make_attn_mask`, then `prefix_forward` and
   `suffix_forward`. Notice the `lax.scan` over 18 stacked layers.

**Session 2: around the model**
1. [preprocess.py](../engine/models/pi05/preprocess.py): what happens to a raw observation.
2. [weights.py](../engine/models/pi05/weights.py): the docstring, the name table, `load_params`.
3. [engine.py](../engine/models/pi05/engine.py): `_prepare`, `warmup`, `device_call`, `infer`.

**Session 3: the optimizations as switches**
1. [options.py](../engine/models/pi05/options.py): the variants.
2. [model.py:35-70](../engine/models/pi05/model.py#L35-L70): `embed_prefix`, E2's skip and batch.
3. [buckets.py](../engine/models/pi05/buckets.py): E3.
4. The tests that prove them: [engine/tests/test_e2_model.py](../engine/tests/test_e2_model.py),
   [engine/tests/test_e3_model.py](../engine/tests/test_e3_model.py), [engine/tests/test_buckets.py](../engine/tests/test_buckets.py).
5. E9: `time_schedule`, `adarms_table` and `sample_actions` in [model.py](../engine/models/pi05/model.py),
   then `ada_modulation` / `ada_rms_apply` and the `modulation` path of `suffix_forward` in
   [gemma.py](../engine/models/pi05/gemma.py), then [engine/tests/test_e9_model.py](../engine/tests/test_e9_model.py).

**Session 4: measuring**
1. [reference/benchlib.py](../reference/benchlib.py): `time_calls`, `stage_split`.
2. [reference/metrics.py](../reference/metrics.py): max_abs and rel_l2.
3. [engine/bench/bench_engine.py](../engine/bench/bench_engine.py), then [sweep.py](../engine/bench/sweep.py).
4. A result file, e.g. `results/phase3/tpu-v5-lite-pi05_libero-e3.json`: match each number to the code that
   wrote it.

**Session 5: kernels (Phase 2)**
1. [lab/lab1_elementwise/kernel.py](../lab/lab1_elementwise/kernel.py)
2. [lab/lab2_matmul/matmul_tpu.py](../lab/lab2_matmul/matmul_tpu.py)
3. The two NOTES.md files next to them.

---

## Part 9: Answers to the self-check questions

<details><summary>1. Why does halving the action horizon barely change a denoising step's time on the TPU?</summary>

A step is memory-bound: its time is the time to read the action expert's ~0.62 GB of weights (~0.87 GB with the adaRMS kernels, §6.4), which is the
same whether 10 or 5 tokens use them. Fewer tokens means less math, but the math was never the limit (10
tokens is far below the v5e's ridge point of ~240 FLOPs per byte). Phase 1 saw exactly this: 10 vs 15
actions gave the same per-step time.
</details>

<details><summary>2. Why does removing a masked token at position 150 not move any real token?</summary>

Positions are `cumsum(mask) − 1`. A masked token adds 0 to the running count, so every token's position
depends only on how many *real* tokens come before it. Removing a masked token doesn't change that count for
anyone. (And padding sits after all real tokens anyway.)
</details>

<details><summary>3. Why can't the engine cut each prompt to its exact length?</summary>

`jit` compiles one program per input shape. Exact lengths would mean a new ~3.3 s compile for every new prompt
length, possibly in the middle of a robot's control loop. Buckets keep the number of shapes small (4), so all
of them can be compiled at startup.
</details>

<details><summary>4. openpi's timer said 0.25 ms for a 52.7 ms inference. What was it measuring?</summary>

How long Python took to *queue* the work. JAX dispatches asynchronously, and openpi's timer stopped without
waiting for the TPU to finish (bottleneck B7).
</details>

<details><summary>5. Why is the noise floor measured CPU vs TPU rather than TPU vs TPU?</summary>

Two runs on the same TPU give identical results (it's deterministic), so TPU vs TPU would set a floor of
zero, and any change of matrix shape would "fail". CPU vs TPU is the natural disagreement between two correct
runs of openpi on different hardware: it measures how far rounding alone can move the answers. (The original
3080-based floor was dropped because the card's memory was faulty.)
</details>

<details><summary>6. Two e2 runs: 34.29 and 34.28 ms. What does that say about E3's 3.8 ms gain?</summary>

The session's own noise is ~0.01 ms, so a 3.8 ms gain is ~300 times the noise. It's real, and it isn't
caused by the TPU warming up or drifting during the session, because the baseline measured the same before
and after.
</details>

<details><summary>7. Why could removing overhead alone never reach 30 ms?</summary>

The ideal time for openpi's full workload (968 prefix tokens, 3 images) was ~31 ms on the v5e. Removing all
overhead would at best reach the ideal, which is above 30. The work itself had to shrink: fewer image tokens
(E2), fewer prompt tokens (E3).
</details>

<details><summary>8. The prefix dominated on both devices. Why was the suffix still important for the TPU?</summary>

Because of how far each part was from its ideal. On the TPU the steps were 2.1× their ideal (the prefix
1.6×), and the TPU's high ridge point makes memory-bound work relatively more expensive. Today the steps are
45% of the time and 1.77× their ideal, the biggest gap left.
</details>

<details><summary>9. Lab 1 reached 51% of peak bandwidth on the TPU. Why doesn't that mean slow streaming?</summary>

Each TPU call has a fixed ~0.19 ms launch-and-collect cost. For a sub-millisecond kernel that's a large share
of the time. Measured as a difference between two sizes (so the fixed cost cancels), extra bytes streamed at
~700 GB/s, 85% of peak.
</details>

<details><summary>10. Why did the TPU prefer large tiles and the GPU small ones?</summary>

A GPU runs many tile programs at once on its many SMs, and small tiles keep them all busy and fit in
registers. A TPU core walks the grid one step at a time with a small cost per step (~0.22 µs), so fewer,
bigger tiles mean less overhead, up to the point where a tile no longer fits in VMEM.
</details>

<details><summary>11. Why is "E3 at bucket 200 = E2" an important result?</summary>

It's a control experiment. At bucket 200 E3 does exactly E2's work, so any difference would be the cost of
E3's machinery (host-side trimming, separate programs). Equal to 0.01 ms means the machinery is free, and all
of E3's gain comes from fewer tokens.
</details>

<details><summary>12. What happens to a 70-token droid prompt?</summary>

It goes to the 128 bucket and works correctly, at about 32.7 ms instead of 31.2. That program was compiled
during warmup, so there's no stall. Nothing is truncated: only a prompt over 200 tokens is cut, by the
tokenizer, exactly as in openpi.
</details>

<details><summary>13. Why does warmup work with dummy inputs?</summary>

`jit` keys its compiled programs on input *shapes and dtypes*, not values. Dummy inputs with the same shapes
and dtypes as real ones (e.g. tokens: int32, length 32) build exactly the programs real requests will reuse.
The values don't matter to the compiler.
</details>

<details><summary>14. Why didn't E3 change the denoising steps?</summary>

Each step reads the action expert's 0.62 GB of weights (0.87 GB with the adaRMS kernels, §6.4) plus the KV cache. E3 shortens the KV cache (fewer
prefix tokens), but the cache is a few MB against 620 MB of weights. The step is memory-bound on the
weights, and E3 doesn't touch the weights.
</details>

<details><summary>15. Why must time_schedule add float32 values one by one instead of using linspace?</summary>

The loop's time is a float32 running sum: 1.0, then 1.0 + dt, then that + dt, each result rounded to
float32. 0.1 has no exact float32 value, so the rounding errors build up: the third time is 0.79999995.
`linspace` computes each value separately, with a single rounding, and gives 0.8. A table built
at 0.8 would hold slightly different modulations from the ones the loop computed, so E9 wouldn't match E3
exactly. Replaying the same additions gives the same numbers.
</details>

<details><summary>16. Why is the table an argument of the program rather than a constant inside it?</summary>

A constant is part of the compiled program, so the program would then depend on the weights: a different
checkpoint (libero vs droid, or a fine-tune) would need its own compile instead of a hit in the persistent
compile cache, and 2.3 MB of numbers would be embedded in the program. As an argument, the table is data,
like the params: the program depends only on shapes and dtypes, exactly as before E9.
</details>

<details><summary>17. What does the NaN test prove that the parity test can't?</summary>

Parity shows E9's answers are close to E3's. It doesn't show *how* they were computed: a program that still
read the kernels and threw the result away (or read them and used them) could pass. Filling the kernels with
NaN makes any use visible, since NaN spreads through every operation. Identical, finite actions prove the
program never uses them.
</details>

<details><summary>18. After E9, which group dominates a step, and how close is it to 700 GB/s?</summary>

The MLP (gate, up and down matmuls): 0.654 of 0.993 ms, 66% of the step, reading 458 MB at 700 GB/s. That's
the practical limit Phase 2 measured for this chip, so the MLP can't get faster without reading fewer bytes
(that's quantization, which changes the answers).
</details>

---

## Part 10: Terms introduced since the primer

- **adaRMS norm:** the action expert's normalization layer, whose scale depends on the denoising time step
  (how the model knows which step it's on).
- **adaRMS table (E9):** every adaRMS modulation one denoising run needs, computed once per step count and
  passed into the compiled program.
- **Byte budget:** the bytes a memory-bound piece of code must read, counted from the shapes. Compared with
  what the trace says it moved.
- **Bucket (prompt length bucket):** one of a few fixed prompt lengths (32, 64, 128, 200). A request runs at
  the smallest that holds its real tokens.
- **Compilation cache (persistent):** compiled programs saved to disk, so a new process loads them in ~0.3 s
  instead of compiling for ~3.3 s.
- **Cross-lowering:** compiling a program for a TPU on a machine without one, from shapes alone, to catch
  errors before using Colab.
- **Device view / end-to-end view:** timing only the TPU program vs timing the whole request, numpy in to
  numpy out.
- **Fixture:** one recorded request (inputs, noise) with openpi's answer, used for parity checks.
- **max_abs / rel_l2:** the worst single-value difference / the overall relative difference between two
  action chunks.
- **Noise floor:** how far two correct runs of the reference disagree (CPU vs TPU). The parity tolerance.
- **Parity:** the engine's answers are within the noise floor of openpi's.
- **`present_slots`:** the camera slots a config ever fills. E2 skips the others.
- **RoPE:** rotary position embedding, how attention knows each token's position. Fed `cumsum(mask) − 1`.
- **Stage split:** prefix and per-step time, from the 1-step and 10-step timings.
- **Sweep:** several engine variants timed and checked in one process and session, baseline first and last.
- **Variant:** a named set of engine options (`e0`, `e2`, `e3`, …).
- **Warmup:** compiling (and running once) every program before serving requests.
