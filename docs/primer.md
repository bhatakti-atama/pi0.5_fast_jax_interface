# Primer: the model, the hardware, and the tools

This is background reading for the π0.5 inference engine project. It assumes
you know what a neural network is, what a matrix multiply is, and some Python.
It assumes nothing about PyTorch, JAX, GPUs, TPUs or compilers.

**How to read it.** Parts 1–3 build on each other: first the model, then the
hardware, then the software. Part 2's section "Putting numbers on π0.5" is the
most important page in the document, because the rest of the project follows
from it. If you get lost, the glossary at the end defines every term.

Numbers marked *(estimate)* are back-of-envelope math. Phase 1 measured the
real ones on the 3080 and a TPU v5e; §2.5 shows both side by side.

---

## Part 1 — The model

### 1.1 What π0.5 is

π0.5 ("pi zero point five") is a **VLA**, a *vision-language-action* model,
from Physical Intelligence. You give it:

- **camera images**: up to 3, each resized to 224×224 pixels (a main camera
  and two wrist cameras in openpi's layout),
- **a text instruction**, e.g. "pick up the red cup",
- **the robot's current state**: joint angles and similar values. In π0.5 these
  are turned into text-like tokens and added to the prompt.

It returns an **action chunk**: the next several actions at once, each a vector of
up to 32 numbers (joint targets, gripper, etc.). The chunk length is the
**action horizon**: 50 in openpi's base π0.5, but **10 for `pi05_libero` and 15
for `pi05_droid`**, the two configs this project benchmarks. The robot carries out the
chunk while the model computes the next one. Producing many actions per
inference is called **action chunking**. It's the main reason a model this big
can control a robot at all.

The model has two parts:

| Part | What it is | Size |
|---|---|---|
| **VLM backbone** ("vision-language model") | PaliGemma: a **SigLIP** image encoder plus the **Gemma 2B** language model | ~0.4B + ~2B parameters |
| **Action expert** | A smaller Gemma-shaped network (`gemma_300m`) that turns noise into actions | ~0.3B parameters |

> **About "FAST".** FAST is a separate *action tokenizer* (it turns actions
> into discrete tokens) used by the `pi0_fast` model and in π0.5's training.
> openpi's π0.5 **inference** doesn't use it. It uses the flow-matching action
> expert described below. The project folder's name includes "fast", but our
> engine targets the flow-matching path.

### 1.2 Transformers in ten minutes

Both parts are **transformers**. What you need to know:

1. **Tokens.** Everything becomes a sequence of vectors called *tokens*. A word
   piece becomes one token. A 224×224 image is cut into 14×14-pixel patches,
   giving 16×16 = **256 tokens per image**. Each token is a vector of
   `width` numbers (2048 for Gemma 2B, 1024 for the action expert).

2. **Layers.** The model is a stack of identical layers (**18** in both of
   π0.5's Gemmas). Each layer has two sub-blocks:
   - **Attention**: each token looks at other tokens and mixes in information
     from them. ("This patch of the image is a cup. The instruction mentions a
     cup.")
   - **MLP** (feed-forward): each token is processed independently through two
     or three big matrix multiplies with a nonlinearity in between.

3. **It's almost all matrix multiplies.** A layer is mostly
   `tokens @ weight_matrix`. With `T` tokens and a weight matrix of size
   `width × out`, that's a `(T × width) @ (width × out)` matmul. The weights are
   the **parameters**. "2B parameters" means about 2 billion numbers in these
   matrices.

4. **Cost rule of thumb.** For each token, every parameter is used in one
   multiply and one add. So a forward pass costs about
   **2 × parameters × tokens** floating-point operations (FLOPs). Remember this
   formula; we'll use it constantly.

### 1.3 Attention, the KV cache, and MQA

In attention, every token produces three vectors: a **query** (Q, "what am I
looking for"), a **key** (K, "what do I contain") and a **value** (V, "what I
pass along"). Each token compares its query against every other token's key and
takes a weighted average of their values.

**KV cache.** If some tokens never change (the images and prompt don't change
while we compute actions), their K and V vectors never change either. We can
compute them once, store them, and reuse them. That stored data is the
**KV cache**. *openpi already does this for π0.5*: it runs the images and prompt
through the backbone once, keeps the KV cache, and the action expert attends to
it on every denoising step.

**MQA (multi-query attention).** Gemma uses 8 query "heads" but only **1**
key/value head. That makes the KV cache 8× smaller. For π0.5 it's only about
18 MB *(estimate)*, which is tiny. Reading the KV cache won't be our bottleneck.

### 1.4 Flow matching: why there are 10 steps

The action expert doesn't output actions in one shot. It uses **flow
matching**, a cousin of the diffusion models used for image generation:

1. Start with pure random noise shaped like an action chunk (50 × 32).
2. Ask the network: "given this noisy chunk, the images and the prompt, which
   direction should I move to get closer to a real action chunk?" The network
   outputs a **velocity**.
3. Take a small step in that direction.
4. Repeat. openpi uses **10 steps** by default.

After 10 steps the noise has become a clean action chunk. Each step is one full
forward pass of the 300M action expert over **50 tokens** (one per action),
attending to the cached prefix. In the code this is a `jax.lax.while_loop` in
`sample_actions` in `openpi/models/pi0.py`.

### 1.5 One inference pass, with real shapes

```
                      ┌─────────────────────── PREFIX (once) ───────────────────────┐
 3 images 224×224 ──► │ SigLIP encoder ──► 3 × 256 = 768 image tokens              │
 prompt + state   ──► │ tokenizer ──► up to 200 text tokens (padded to 200)         │
                      │ concat ──► ~968 tokens ──► Gemma 2B (18 layers) ──► KV cache │
                      └──────────────────────────────────────────────────────────────┘
                                                     │ (KV cache, ~18 MB)
                      ┌──────────────────── SUFFIX (×10 steps) ──────────────────────┐
 noise (50×32)    ──► │ embed 50 action tokens + timestep                            │
                      │ action expert (18 layers, attends to KV cache) ──► velocity  │
                      │ x ← x + dt · velocity                                        │
                      └──────────────────────────────────────────────────────────────┘
                                                     │
                                         action chunk (50 × 32)
```

Model dimensions (from `openpi/models/gemma.py`):

| | Gemma 2B (backbone) | gemma_300m (action expert) |
|---|---|---|
| width | 2048 | 1024 |
| layers | 18 | 18 |
| MLP hidden size | 16,384 | 4,096 |
| query heads / KV heads | 8 / 1 | 8 / 1 |
| head size | 256 | 256 |
| tokens processed | ~968 (once) | 50 (×10 steps) |

Note one thing now: the prefix is **big but runs once**, and the suffix is
**small but runs 10 times**. Part 2 shows why these behave completely
differently on hardware.

---

## Part 2 — The hardware

### 2.1 The memory hierarchy: warehouse and workbench

Every accelerator (GPU or TPU) has the same basic layout:

- **Compute units** do the math. They're extremely fast.
- **On-chip memory** sits right next to them: small (kilobytes to tens of
  megabytes) and very fast. On NVIDIA GPUs it's called **shared memory /
  SRAM / L1**. On TPUs it's called **VMEM** ("vector memory").
- **HBM** ("high-bandwidth memory") is the main memory: big (10–32 GB), and
  slow compared to the compute units. Your 3080's "10 GB VRAM" is this memory
  (technically GDDR6X, but the role is the same).

Think of a carpenter. HBM is the **warehouse**: everything is stored there, but
fetching from it takes time. On-chip memory is the **workbench**: tiny, but
whatever is on it can be used immediately. The compute units are the
carpenter's **hands**.

The model's weights live in HBM. To use a weight, the chip has to bring it from
HBM onto the workbench. That trip has a speed limit, the **memory bandwidth**,
measured in GB/s.

### 2.2 Compute-bound vs memory-bound

Every operation needs some work from the hands (FLOPs) and some trips to the
warehouse (bytes moved). Whichever takes longer sets the time:

```
time ≈ max( FLOPs / peak_FLOPs_per_second ,  bytes / bandwidth )
```

- If the math takes longer, the operation is **compute-bound**. The hands are
  the bottleneck.
- If the fetching takes longer, it's **memory-bound** (or
  **bandwidth-bound**). The hands sit idle waiting for materials.

**Arithmetic intensity** is FLOPs ÷ bytes: how much work you do per byte you
fetch. Each chip has a **ridge point** = peak FLOP/s ÷ bandwidth. Operations
with intensity above the ridge are compute-bound; below it, memory-bound. A
chart of this is called a **roofline**.

**Worked example: a matmul with T tokens.** A weight matrix with `P`
parameters in bf16 (2 bytes each) costs `2P` bytes to read and `2·P·T` FLOPs to
use. Intensity ≈ `2PT / 2P` = **T**. *The number of tokens is the arithmetic
intensity.* So:

- many tokens (the ~968-token prefix): high intensity, **compute-bound**,
- few tokens (50 action tokens): low intensity, often **memory-bound**.

### 2.3 Why batch size 1 is special

Servers that run chatbots process many requests together (a large *batch*).
Then each weight fetched from HBM is reused across hundreds of requests, so the
hardware stays compute-bound and efficient.

A robot sends one request at a time (**batch size 1**). Nothing is shared, so
every inference has to stream the weights out of HBM on its own. Most
"make LLMs fast" advice is about throughput (requests per second). Ours is about
**latency** (milliseconds for one request), and the tricks differ:

- **Moving fewer bytes** matters a lot → smaller weights (quantization, §3.4).
- **Fixed overheads** matter a lot. Launching hundreds of tiny GPU operations,
  each with a few microseconds of startup, adds up when the useful work is
  small.
- **Consistency** matters. A robot cares about the slow outliers (p99), not
  only the average.

### 2.4 GPU vs TPU

| | NVIDIA GPU (your RTX 3080) | Google TPU |
|---|---|---|
| Compute units | 68 **SMs** (streaming multiprocessors), each running many threads; **tensor cores** inside do small matrix multiplies | 1–2 **TensorCores** per chip, each with big **MXUs** (matrix units) plus a **VPU** (vector unit) for elementwise math |
| How matmul works | Thousands of threads, each computing a little tile | **Systolic array**: a 128×128 (256×256 on v6e) grid of multipliers that data flows through like a pipeline. Very efficient on large, regular matmuls |
| On-chip memory | ~100 KB shared memory per SM + 5 MB L2 cache | **VMEM**, tens of MiB per core (size varies by generation), managed explicitly by the compiler or by you |
| Programming model | Flexible, many threads, lots of hardware handling things for you | Rigid, a few big operations, the compiler plans everything ahead of time |
| Who writes kernels | CUDA, Triton | XLA (automatically), Pallas (by hand) |

Rough specs *(published peaks; real code reaches less)*:

| Chip | bf16 peak | HBM bandwidth | HBM size | Ridge point (FLOPs/byte) |
|---|---|---|---|---|
| RTX 3080 | ~59 TFLOP/s (with fp32 accumulate) | 760 GB/s | 10 GB | ~78 |
| TPU v2 (per chip, 2 cores) | ~45 TFLOP/s | ~700 GB/s | 16 GB (8 per core) | ~65 |
| TPU v4 | ~275 TFLOP/s | ~1,200 GB/s | 32 GB | ~230 |
| TPU v5e | ~197 TFLOP/s | ~820 GB/s | 16 GB | ~240 |
| TPU v6e (Trillium) | ~918 TFLOP/s | ~1,640 GB/s | 32 GB | ~560 |

TPUs have a **higher ridge point**: a lot of compute per byte of bandwidth. So
on a TPU, *more* of our work ends up memory-bound.

**Measured in Phase 2** ([docs/phase2-lab.md](phase2-lab.md)): on the Colab v5e, extra bytes stream at
~700 GB/s (85% of the published 819), but every call of a compiled program also pays ~0.19 ms of fixed
cost to launch and collect it. The RTX 3080 reached 77% of its 760 GB/s on a simple elementwise kernel.

### 2.5 Putting numbers on π0.5 ★

Using the formulas above, with weights in bf16 (2 bytes) *(all estimates)*:

**Prefix (once):** SigLIP ~0.4B params × 768 tokens, plus Gemma 2B ~2B params ×
~968 tokens.
- FLOPs ≈ 2 × (0.4B × 768 + 2B × 968) ≈ **4.5 TFLOP**
- Bytes ≈ (0.4B + 2B) × 2 ≈ **4.8 GB**
- Intensity ≈ ~950, far above every chip's ridge → **compute-bound**

**Suffix (per step):** ~0.31B params × 50 tokens.
- FLOPs ≈ 2 × 0.31B × 50 ≈ **31 GFLOP**
- Bytes ≈ 0.31B × 2 ≈ **0.62 GB** (+ ~18 MB KV cache)
  - *Measured 2026-12-11 (E3 trace):* a step must read **~0.87 GB**: 0.62 GB of attention and MLP weights,
    0.23 GB of adaRMS kernels (two [1024, 3072] per layer, which this estimate missed) and ~10 MB of KV
    cache. The trace shows 0.90 GB moved per step at ~660 GB/s. See `docs/phase3-results.md`,
    "Denoising step breakdown".
  - *Since E9 (2026-12-11):* the adaRMS output depends only on the timestep, so the engine computes it once
    per step count. A step now reads **~0.63 GB**, moves 0.67 GB at ~680 GB/s, and takes 0.99 ms (was 1.37).
- Intensity ≈ 50, below every chip's ridge → **memory-bound**
- ×10 steps → **6.4 GB** read in total. The action expert's weights get pulled
  from HBM ten times.

Ideal-case times (the "speed of light"; real code is slower):

| Chip | Prefix (compute) | Suffix ×10 (bandwidth) | Ideal total |
|---|---|---|---|
| RTX 3080 | ~76 ms | ~8 ms | **~85 ms** |
| RTX 3080, *measured* (Phase 1) | 120.6 ms | 40.8 ms | **161.4 ms** |
| TPU v5e | ~23 ms | ~8 ms | **~31 ms** |
| TPU v5e, *measured* (Phase 1) | 36.7 ms | 16.0 ms | **52.7 ms** |
| TPU v5e, engine E3, *measured* (2026-12-10) | 16.7 ms | 13.8 ms | **30.5 ms** |
| TPU v5e, ideal for E3's smaller workload *(estimate)* | ~13 ms | ~7.8 ms | **~21 ms** |
| TPU v5e, engine E9, *measured* (2026-12-11) | 16.8 ms | 10.0 ms | **26.8 ms** |
| TPU v6e | ~5 ms | ~4 ms | **~9 ms** |

The first measured rows come from Phase 1 ([docs/phase1-baseline.md](phase1-baseline.md)). The E3 rows
come from [docs/phase3-results.md](phase3-results.md): the engine skips the blank camera and most of the
prompt padding, so it does less work (544 prefix tokens instead of 968), and its own ideal drops to ~21 ms.
Measured there: each prompt token costs ~22 µs on the v5e, close to the ~20 µs that 4 GFLOP per token at
peak predicts. The prefix is 1.6× its
ideal, the suffix 5.1×, so the denoising loop has the most waste relative to its ideal. On the v5e the prefix is
1.6× its ideal and the suffix 2.1×; the 30 ms target is about the v5e's ideal for today's
workload, so the engine has to do less work as well as waste less time.

What this tells us:

1. **On your 3080, the prefix dominates.** Speeding up the action expert alone
   won't change much locally. Don't let local numbers mislead you about TPU
   priorities.
2. **On TPUs, the suffix is a large share**, and it's memory-bound. Halving its
   bytes (INT8 weights) or quartering them (INT4) cuts its time almost
   proportionally.
3. **The prefix can only get faster by doing less work or cheaper work**:
   - fewer tokens: don't run SigLIP on camera slots that are masked out, and
     don't pad the prompt to 200 tokens when it's 30;
   - cheaper math: INT8 matmuls run about 2× faster than bf16 on v5e/v6e MXUs,
     but that changes numerics more than weight-only quantization does;
   - better hardware use: keeping the MXU busy.
4. **Overheads aren't in this table** and may be large at batch size 1:
   launching small operations, the loop control in `while_loop`, Python
   overhead, and moving inputs and outputs between CPU and device. Profiling
   (§3.5) shows how much.

The whole project is about closing the gap between measured latency and these
ideal numbers, then moving the ideal numbers down by moving fewer bytes and
doing fewer FLOPs.

---

## Part 3 — The software stack

```
your Python code (JAX)  ──trace──►  jaxpr  ──lower──►  HLO  ──XLA compiler──►  machine code for GPU/TPU
                                                         ▲
                              Pallas kernels slot in here as hand-written custom operations
```

### 3.1 JAX

JAX looks like NumPy (`jax.numpy as jnp`, `jnp.dot`, `jnp.exp`), but it adds
**transformations** that take a function and return a new function:

- **`jax.jit(f)`** compiles `f` for the accelerator. The first call is slow
  because it compiles, which can take tens of seconds for π0.5. Later calls are
  fast.
- `jax.grad(f)` computes gradients (training; we won't need it much).
- `jax.vmap(f)` vectorizes over a batch.

Rules you'll run into right away:

1. **Tracing.** `jit` doesn't run your Python with real numbers. It runs it once
   with placeholder "tracers" to record which operations happen, then compiles
   that recording. So a Python `print(x)` inside a jitted function prints a
   tracer, not a value, and `if x > 0:` on an array fails. Use
   `jax.lax.cond`, `jax.lax.while_loop` and `jax.lax.scan` for control flow.
2. **Static shapes.** Compiled code is specialized to exact array shapes. A new
   shape means a full recompile. That's why openpi pads prompts to a fixed 200
   tokens: it avoids recompiling for every prompt length.
3. **Pure functions.** No hidden state. Model weights are passed in as
   arguments, typically a nested dict-like structure of arrays called a
   **pytree**.
4. **Async dispatch.** JAX returns immediately and runs the work in the
   background. **When you time something, call `.block_until_ready()` on the
   result**, or you'll measure how fast Python queued the work, not how long it
   ran.

openpi uses **Flax NNX** (a neural-network library on top of JAX) to define
layers.

### 3.2 XLA

**XLA** ("accelerated linear algebra") is the compiler behind `jit`. It receives
a graph of operations in a format called **HLO** and optimizes it. The most
important optimization is **fusion**: merging several operations into one
kernel so intermediate results stay on the workbench and never make the trip to
the warehouse.

Example: `y = gelu(x @ W + b)`. Without fusion: matmul → write to HBM → read →
add bias → write → read → gelu → write. With fusion, the bias add and gelu
happen as the matmul's results come out.

XLA is very good at standard patterns. It's weaker at:
- unusual data formats (e.g. INT4 weights packed two per byte that need
  unpacking right before the multiply),
- very specific memory plans across operations,
- tiny batch-size-1 operations where overhead dominates.

That's where custom kernels come in.

### 3.3 Pallas

A **kernel** is a single program the accelerator runs: one operation (or a few
fused ones) written at a low level. **Pallas** is JAX's way to write kernels in
Python-like code. You control what moves between HBM and on-chip memory, and
when.

Core ideas:

- **Grid.** You split the problem into tiles and the kernel runs once per tile.
  A grid of `(8, 4)` means 32 kernel invocations, each handling one tile.
- **`BlockSpec`.** For each input and output, describes *which tile* each grid
  step sees: its block shape, plus a function from grid index to block
  position. Pallas uses this to copy the right slice from HBM onto the
  workbench before your kernel body runs.
- **Refs.** Inside the kernel you get references (`x_ref`) to the on-chip
  tiles. You read with `x_ref[...]`, compute, and write to `o_ref[...]`.

A tiled matmul in words: "for each output tile `(i, j)`, loop over `k`, load
tile `A[i, k]` and tile `B[k, j]` onto the workbench, multiply them, and add
the result to an accumulator. Write the accumulator to `C[i, j]`." Choosing
tile sizes that fit on-chip memory and match the MXU is most of the craft.

**Important for this project: Pallas has different backends.**

| Where | Pallas lowers to | Memory model |
|---|---|---|
| RTX 3080 (Ampere) | **Triton** | GPU shared memory; Triton manages much of it for you |
| TPU | **Mosaic** | Explicit VMEM/HBM, `pltpu` memory spaces, DMA control |
| CPU | **interpret mode** (`interpret=True`) | Simulated; slow, but checks correctness and runs TPU-style kernels anywhere |

The ideas (grid, `BlockSpec`, tiling) carry over between backends. The details
and performance don't. Kernels you write on the 3080 teach the concepts; TPU
performance has to be measured on a TPU.

### 3.4 Quantization

**Quantization** means storing numbers with fewer bits:

| Format | Bits | Bytes per weight | Relative size |
|---|---|---|---|
| float32 | 32 | 4 | 2× |
| **bfloat16** (default) | 16 | 2 | 1× |
| INT8 | 8 | 1 | ½ |
| INT4 | 4 | 0.5 | ¼ |

An INT8 weight is a whole number from −128 to 127. To recover the real value,
multiply by a **scale**: `real ≈ int_value × scale`. One scale shared by a group
of weights (e.g. 128 of them, the **group size**) keeps accuracy reasonable.

**Weight-only quantization** (written **W8A16** or **W4A16**: 8- or 4-bit
weights, 16-bit activations) stores weights small in HBM and converts them back
to bf16 **on the workbench**, right before the multiply. The math stays bf16;
only the warehouse trip shrinks. That's exactly what a **memory-bound** step
needs, such as π0.5's suffix. It does little for the **compute-bound** prefix,
because there the trip wasn't the bottleneck.

Converting on the workbench, inside the matmul kernel, is the part XLA doesn't
do well on its own. That's why a W4A16 Pallas kernel was planned as a toy-lab
exercise (deferred in Phase 2 to tackle the memory bottleneck without changing
numerics first).

**Accuracy check:** quantization changes the numbers slightly, so every
optimization gets compared to the original: same inputs and the same starting
noise, then measure how far the output actions drift.

### 3.5 Measuring honestly

Benchmarking is easy to get wrong. The rules:

1. **Warm up.** Exclude the first call (compile time) and a few more after it.
2. **Block.** `out.block_until_ready()` before stopping the timer.
3. **Repeat.** Run 100+ times and report **p50** (median: the typical case) and
   **p99** (only 1 in 100 runs is slower: the bad case a robot will see).
4. **Fix the inputs.** Same images, prompt and random seed, so runs are
   comparable.
5. **Separate what you measure.** Device compute alone, versus end to end
   including moving data between CPU and device.
6. **Watch the fixed cost per call.** Each call has a fixed launch-and-collect
   cost (~0.19 ms measured on a v5e). For a 50 ms model it barely matters; for a
   0.5 ms kernel it's a third of the time. Time small kernels as the difference
   of two sizes, many repetitions per call, or with the profiler.

**Profiling** shows *where* the time goes. `jax.profiler` records a **trace**: a
timeline of every kernel that ran on the device and for how long. You open it
in **Perfetto** (a web-based trace viewer) or TensorBoard. A trace answers
questions like: "how long is the prefix vs. the 10 suffix steps?", "which
kernels take the most time?", "are there gaps where the device sits idle
waiting?". Those gaps are overhead.

You can also inspect what XLA produced: `jax.jit(f).lower(...).compile()` lets
you dump the optimized HLO to see what got fused.

---

## Part 4 — How this maps onto the project

| Phase | What you do | Concepts from this primer |
|---|---|---|
| 1. Baseline on the 3080 | Run stock openpi π0.5, time it, profile it | §1.5, §2.5, §3.1, §3.5 |
| 2. Pallas toy lab | Tiled vector op → tiled matmul (W4A16 matmul deferred) | §2.1–2.2, §3.3, §3.5 |
| 3. TPU optimization | Quantize the suffix, cut prefix waste, remove overhead, verify every change | All of Part 2, §3.2–3.5 |

---

## Glossary

- **Action chunk**: the 50 future actions π0.5 outputs in one inference.
- **Action expert**: π0.5's 300M-parameter network that produces actions by
  denoising.
- **Arithmetic intensity**: FLOPs per byte moved. High → compute-bound,
  low → memory-bound.
- **Batch size**: how many independent requests are processed together. Ours
  is 1.
- **bf16 / bfloat16**: 16-bit floating-point format; the default for π0.5.
- **`BlockSpec`**: Pallas description of which tile of an array each kernel
  invocation sees.
- **Compute-bound**: limited by math speed.
- **Denoising step**: one flow-matching iteration; π0.5 does 10.
- **Flow matching**: method that turns noise into a sample by following a
  learned velocity over several steps.
- **FLOP**: one floating-point add or multiply. TFLOP = 10¹², GFLOP = 10⁹.
- **Fusion**: XLA merging operations so intermediates stay on chip.
- **Grid** (Pallas): how many kernel invocations, one per tile.
- **HBM**: main accelerator memory; large, comparatively slow.
- **HLO**: XLA's internal description of a program.
- **jit**: JAX's compile-this-function transformation.
- **Kernel**: one low-level program the accelerator runs.
- **KV cache**: stored keys and values for tokens that don't change.
- **Latency**: time for one request. **Throughput**: requests per second.
- **Memory-bound / bandwidth-bound**: limited by how fast data arrives from HBM.
- **Mosaic**: the TPU backend of Pallas.
- **MQA**: multi-query attention; many query heads share one key/value head.
- **MXU**: a TPU's matrix-multiply unit (a systolic array).
- **p50 / p99**: the median, and the time that 99% of runs beat.
- **PaliGemma**: Google's vision-language model; π0.5's backbone.
- **Pallas**: JAX's kernel-writing language.
- **Prefix / suffix**: in π0.5, the image+prompt tokens (run once) vs. the
  action tokens (run every step).
- **Pytree**: JAX's name for nested containers (dicts, lists) of arrays.
- **Quantization**: storing numbers in fewer bits (INT8, INT4).
- **Ridge point**: a chip's peak FLOP/s ÷ bandwidth; the intensity where
  compute-bound and memory-bound meet.
- **Roofline**: a chart of achievable speed vs. arithmetic intensity.
- **SigLIP**: the image encoder in PaliGemma.
- **SM**: an NVIDIA GPU's compute block. The 3080 has 68.
- **Systolic array**: grid of multipliers that data pulses through; how MXUs
  multiply matrices.
- **TensorCore** (TPU): a TPU core. Not the same as an NVIDIA *tensor core*.
- **Token**: one vector in the model's input sequence.
- **Tracing**: how `jit` records your function with placeholder values.
- **Triton**: GPU kernel language; Pallas's GPU backend on your 3080.
- **VLA**: vision-language-action model.
- **VMEM**: a TPU's fast on-chip memory (the "workbench").
- **W4A16 / W8A16**: 4- or 8-bit weights with 16-bit activations
  (weight-only quantization).
- **XLA**: the compiler that turns JAX programs into accelerator code.

---

## Further reading (roughly in order)

1. **How to Scale Your Model**, the JAX team's free book on TPUs, rooflines and
   transformer math. Chapters 1–2 and the inference chapter fit this project
   best: https://jax-ml.github.io/scaling-book/
2. **JAX "Thinking in JAX"** and the `jit` tutorial: https://docs.jax.dev/
3. **Pallas docs**: the quickstart first, then the TPU section:
   https://docs.jax.dev/en/latest/pallas/index.html
4. **π0 paper** (architecture and flow matching): arXiv 2410.24164
5. **π0.5 paper**: arXiv 2504.16054
6. **openpi source**: `src/openpi/models/pi0.py` (`sample_actions`,
   `embed_prefix`, `embed_suffix`) and `src/openpi/models/gemma.py`.
