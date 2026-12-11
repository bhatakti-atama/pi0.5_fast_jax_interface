# Phase 3: engine results

Roadmap steps from the [design spec](superpowers/specs/2026-12-04-pi05-tpu-inference-engine-design.md) §7.
Each step is measured with the Phase 1 protocol (spec §6) on a Colab TPU, following the
[runbook](colab-tpu-runbook.md). Terms are explained in the [primer](primer.md).

## E0: parity engine (2026-12-07)

E0 is a lean π0.5 written in plain JAX 0.12.1 ([engine/models/pi05/](../engine/models/pi05/)). It loads
openpi's checkpoints, never imports openpi, and does the same math in the same dtypes. On purpose, it keeps
openpi's inefficiencies for E1 to remove: stacked layer weights under `lax.scan` (B8), the `while_loop` over
denoising steps (B5), three separate SigLIP calls, and the blank camera slot (B1).

Measured on a TPU v5e-1 (`TPU v5 lite`), JAX 0.12.1, project commit `b539471`, the same
`LIBTPU_INIT_ARGS` as Phase 1. Device view: inputs already on the device, jitted call only, 200 timed calls.
openpi rows come from Phase 1 (same TPU type, JAX 0.5.3).

### `pi05_libero`

| | Device p50 / p99 | Prefix | Per step | End-to-end p50 / p99 | Device ÷ ideal (~31 ms) | Parity worst max_abs / rel_l2 |
|---|---|---|---|---|---|---|
| openpi baseline | 52.7 / 53.1 ms | 36.7 ms | 1.60 ms | 61.7 / 64.1 ms | 1.70× | (reference) |
| **E0** | **43.2 / 43.4 ms** | **29.2 ms** | **1.40 ms** | **45.9 / 47.1 ms** | **1.39×** | 0.0075 / 0.0042 (floor 0.0133 / 0.0087) **pass** |

### `pi05_droid`

| | Device p50 / p99 | Prefix | Per step | End-to-end p50 / p99 | Device ÷ ideal | Parity worst max_abs / rel_l2 |
|---|---|---|---|---|---|---|
| openpi baseline | 52.4 / 52.8 ms | 36.5 ms | 1.59 ms | 60.6 / 62.8 ms | (no estimate) | (reference) |
| **E0** | **43.2 / 43.4 ms** | **29.3 ms** | **1.39 ms** | **46.2 / 47.8 ms** | (no estimate) | 0.134 / 0.0149 (floor 0.254 / 0.0236) **pass** |

The roofline estimate (primer §2.5) was worked out for `pi05_libero` only. droid runs the same network with
a longer prompt, and its device time matches libero's, so ~31 ms is a fair guide for it too.

By stage, against the ideal (libero): prefix 29.2 ms vs ~23 ms (**1.27×**, was 1.6×); 10 denoising steps
14.0 ms vs ~7.8 ms (**1.79×**, was 2.1×).

### Parity

The lossless rule (spec §7.3): on the same device type, E0's actions must be no further from openpi's than openpi on
CPU is from openpi on TPU (the noise floor, [phase1-baseline.md](phase1-baseline.md)). Each config uses all
32 golden fixtures, compares in robot-action units, and must stay under both the worst max_abs and the
worst rel_l2 of the floor.

| Config | Device | Worst max_abs | Worst rel_l2 | Mean rel_l2 | Share of floor (max_abs / rel_l2) |
|---|---|---|---|---|---|
| `pi05_libero` | CPU | 0.0055 | 0.0042 | 0.0025 | 41% / 48% |
| `pi05_libero` | TPU | 0.0075 | 0.0042 | 0.0027 | 56% / 48% |
| `pi05_droid` | CPU | 0.211 | 0.0223 | 0.0069 | 83% / 94% |
| `pi05_droid` | TPU | 0.134 | 0.0149 | 0.0063 | 53% / 63% |

droid passed with little room on the CPU (94% of the rel_l2 floor). On the TPU, where the engine actually
runs, the room is wider (63%). The tolerance was never changed. droid is noisier for both openpi and E0
because its action values are larger and its 10-step loop amplifies one bf16 rounding difference more (see
the run-to-run section of the Phase 1 doc).

Raw files: [results/phase3/](../results/phase3/) (`tpu-v5-lite-*-e0.json` timing,
`*-parity-e0-{cpu,tpu}.json` parity, `tpu-tests.log` on-TPU tests: 2 of 2 passed).

### Other measurements

- **First (compiling) call:** 2.5 s for E0 vs 4.0–4.2 s for openpi.
- **Peak device memory:** 6.73 GB for both. This is almost all bf16 weights (~3.3 B parameters × 2 bytes).
- **Checkpoint load:** 71 s (libero) and 338 s (droid), timed after the parity step had already downloaded
  the checkpoint. These numbers aren't part of the protocol and haven't been looked into. The droid number
  is unexplained (its checkpoint has the same size). Startup isn't a latency target, but check it if it
  becomes a nuisance.
- **Host overhead (end-to-end minus device):** about 2.7 ms for E0 vs about 9 ms for openpi's policy
  wrapper. Both include the same preprocessing (resize, normalize, tokenize).

### What E0 tells E1

**E0 was expected to land at about the baseline latency. Instead it's 9.5 ms (18%) faster on device**,
while giving the same actions within the noise floor. That's far outside run-to-run noise: E0's libero
and droid runs agree to 0.01 ms, openpi's to 0.3 ms, and each run's p99 is within 0.3 ms of its p50.

This is **not** a speedup from E0's code, and it shouldn't be quoted as one. Two things changed at once
(benchmark rule 7): the implementation (openpi → E0) and the compiler (JAX/XLA 0.5.3 → 0.12.1). The likeliest
explanation is the newer XLA. Most of the gain is in the prefix (−7.5 ms, of which SigLIP + Gemma 2B is
almost all the work), and the rest is spread over the steps (−0.2 ms each). Phase 1 found that slicing
stacked weights (`dynamic-slice`, B8) takes 11.6 ms per inference on this TPU. A newer XLA that fuses
those slices into the matmuls that read them would save about this much. This is a hypothesis and hasn't
been measured.

Consequences for E1:

1. **E1's baseline is E0** (same device, same JAX 0.12.1, same flags), not openpi. From here on, every step
   is compared to the step before it.
2. **E1 opens by tracing E0** with the profiler to see whether `dynamic-slice` is still ~22% of device time.
   If XLA 0.12.1 already fuses it, B8's ~11.6 ms budget is mostly gone. E1's other items (fixed-trip
   or unrolled loop, buffer donation, persistent compilation cache) then matter more, and E1's expected gain
   should be revised before the work starts.
3. **The 30 ms target is now 13 ms away** (43.2 ms vs ≤ 30 ms), and E0 sits at 1.39× its ideal. As Phase 1
   said, cutting overhead alone can't close that gap. The work itself has to shrink: skip the blank camera
   (E2), shorten the prompt padding (E3), and read fewer weight bytes per step (E4/E5). The steps are the
   furthest from ideal (1.79×), so the suffix still has the most room relative to its size.

### E0 trace: is the weight slicing (B8) still there? (2026-12-07)

Consequence 2 above asked for this before E1 starts. [engine/bench/trace_engine.py](../engine/bench/trace_engine.py)
recorded 5 steady-state inferences of E0 on `pi05_libero`, once with `num_steps=10` and once with
`num_steps=1` (same TPU v5e-1, JAX 0.12.1, commit `c77dfec`). Raw file:
`results/phase3/tpu-v5-lite-pi05_libero-e0-trace-summary.json`.

| | openpi, JAX 0.5.3 (Phase 1) | E0, JAX 0.12.1 |
|---|---|---|
| Traced inference (device) | 51.6 ms | 42.6 ms |
| All `dynamic-slice` kernels | **11.63 ms (22.5%)** | **1.25 ms (2.9%)**: prefix ~1.20 ms, ~0.004 ms per step |
| `dynamic-slice_bitcast_fusion` (the weight slices) | 11.63 ms, 558 kernels | 0.04 ms, 360 kernels |
| Device idle inside one call | 0.002 ms | 0.001 ms |
| `while` op itself | (not listed) | 0.05 ms |

**Answer: the newer compiler already removed B8.** XLA 0.12.1 reads each layer's slice of the stacked weights
directly inside the kernel that uses it, instead of copying it out first. The generic `fusion` time rose only
~1.5 ms while the slicing fell ~10.4 ms, which accounts for most of E0's 9.5 ms gain over openpi. The ~1.1 ms
still listed (`constant_dynamic-slice_fusion`, 243 kernels) is all in the prefix.

Other things the trace shows:

- **No gaps to close.** The device is busy for the whole call, and the denoising `while` loop costs 0.05 ms.
  A fixed-trip or unrolled loop (B5) has almost nothing to gain on the device.
- **`bitcast_add_fusion` (6.77 ms, 21 kernels, ~0.32 ms each) is entirely in the prefix** (the 1-step trace has
  the same 6.78 ms) and is unchanged from openpi. Its size fits a large prefix matmul fused with a residual add
  (e.g. Gemma's MLP down-projection over ~970 tokens is ~65 GFLOP, ~0.33 ms at the v5e's peak), i.e. real
  compute rather than waste. That's an estimate: the raw trace or the compiled HLO would confirm it.
- **The denoising steps are generic `fusion` kernels:** (33.09 − 21.02) / 9 = 1.34 ms per step, against a
  memory-bound ideal of ~0.78 ms. The steps' remaining gap is weight-read bandwidth (~55% of peak, as Phase 2
  suspected), not slicing or loop overhead.

**For E1:** the spec's "up to ~11.6 ms" estimate for E1 no longer holds. Per-layer weights and the fixed-trip
loop can gain at most ~1.3 ms between them. E1's scope is being revised before any work starts.

### Lessons from E0

**From the TPU run**

1. **Parity holds on real TPU hardware, with more room than on the CPU.** droid used 94% of its rel_l2
   allowance on the CPU but 63% on the TPU. On the same chip, E0 and openpi run their matmuls on the same
   hardware units, which most likely round the same way, leaving mainly the compiler version as a difference.
2. **TPU latency is very steady.** p99 sits only 0.2–0.3 ms above p50 over 200 calls, in both views. For a
   robot control loop, a predictable 43 ms is worth as much as a fast average.
3. **Prompt length doesn't change the time.** libero and droid take the same 43.2 ms even though droid's
   prompt also carries the robot state. Every prompt is padded to 200 tokens, so the TPU does the same
   work for a short prompt as for a long one. That padding is wasted work, and it's what E3 targets.
4. **The weights take almost all of the memory.** Peak device memory is 6.73 GB for both E0 and openpi,
   about the size of ~3.3 B bf16 parameters. Activations and the KV cache are small next to them. The v5e
   has 16 GB, so memory isn't the limit at batch size 1. What limits each denoising step is how fast those
   weights can be read.
5. **Less work around the model helps too.** E0 spends ~2.7 ms on the host (preprocessing plus transfers)
   vs ~9 ms for openpi's policy wrapper. It compiles in 2.5 s instead of 4.0–4.2 s.
6. **The newer compiler was a free 9.5 ms.** The same math compiled by JAX/XLA 0.12.1 instead of 0.5.3 is
   18% faster on device. Because the code and the compiler changed together, the gain can't be split
   between them. Every later step therefore changes one thing and compares against the step before it.
7. **Not every number is understood yet.** Loading droid's checkpoint took 338 s vs 71 s for libero. Colab's
   VM also warns that transparent hugepages are off (slower TPU runtime startup). Neither affects
   inference latency; both are noted in case startup time ever matters.

**From building it**

8. **"Same answers" means "within rounding noise", not "identical".** bf16 keeps about 3 significant
   digits, and 10 denoising steps amplify a last-digit difference. The pass line has to be measured (the
   CPU-vs-TPU noise floor) before it can separate a bug from noise.
9. **Matching openpi means copying its exact dtypes.** Details such as `(1 + scale)` in bf16, attention
   logits in f32 then cast down, or which Linear layers run in f32 each moved the error. Most of the work
   in a same-math rewrite is getting those right.
10. **droid is naturally more sensitive than libero.** Its error is ~10× libero's, and so is openpi's own
    run-to-run drift on droid. It's a property of that model, not an engine bug.
11. **Locating a bug and passing the gate are separate checks.** Stage-by-stage checks (image tokens, KV
    cache, first velocity) find where a bug is. Only the action-level check decides pass or fail. The stage
    checks were loosened for JAX-version rounding drift; the gate never was.
12. **Real checkpoints have quirks that test models don't.** droid's checkpoint names its weights without
    the trailing `/value` that libero's has. Only loading the real file showed it, so tests run against the
    real checkpoints as well as tiny random models.
13. **A whole-branch review before the TPU run paid off.** It caught droid being scored against libero's
    roofline, and a failed benchmark that would have stopped the next config and cost a Colab session.

## E2: skip config-absent camera slots (2026-12-08)

E2 stops computing camera slots that the config marks absent. Both `pi05_libero` and `pi05_droid` only ever
fill 2 of the 3 slots: openpi sends slot 3 (`right_wrist_0_rgb`) as a black image with its mask off. E2 also
folds in two items from E1: the present slots go through SigLIP in one batch, and an opt-in persistent
compilation cache. Code: [engine/models/pi05/options.py](../engine/models/pi05/options.py), `embed_prefix` in
[model.py](../engine/models/pi05/model.py). Plan: [2026-12-07-phase3-e2-skip-absent-slots.md](superpowers/plans/2026-12-07-phase3-e2-skip-absent-slots.md).

Nothing is removed. A config that fills all 3 slots skips nothing. A present camera that drops out for one
request is still encoded and masked. Inputs that mark an absent slot present are refused with an error.

Measured on a TPU v5e-1 (`TPU v5 lite`), JAX 0.12.1, project commit `adbf0dd`, the same `LIBTPU_INIT_ARGS`
as E0. TPU tests: 2 of 2 passed.

### Results

| | `pi05_libero` | `pi05_droid` |
|---|---|---|
| Device p50 / p99 | **34.2 / 34.7 ms** (E0 43.2 / 43.4) | **34.2 / 34.5 ms** (E0 43.2 / 43.4) |
| Change vs E0 | **−8.9 ms (−21%)** | **−9.0 ms (−21%)** |
| Prefix / per step | 20.5 ms / 1.37 ms (E0 29.2 / 1.40) | 20.4 ms / 1.38 ms (E0 29.3 / 1.39) |
| End-to-end p50 / p99 | 37.2 / 38.7 ms (E0 45.9 / 47.1) | 37.0 / 38.6 ms (E0 46.2 / 47.8) |
| TPU parity, worst max_abs / rel_l2 | 0.0079 / 0.0047: 60% / 53% of floor, **pass** | 0.118 / 0.0142: 46% / 60% of floor, **pass** |
| CPU parity, worst max_abs / rel_l2 | 0.0063 / 0.0054: 47% / 62%, pass | 0.133 / 0.0181: 52% / 77%, pass |
| First call, cold / warm compilation cache | 3.3 s / 0.32 s | 3.3 s / 0.37 s |
| Peak device memory | 6.73 GB (unchanged) | 6.73 GB (unchanged) |

The 30 ms target (libero) is now 4.2 ms away. Against the fixed ~31 ms ideal from Phase 1, E2 is at 1.10×.
That ideal was worked out for the full 968-token prefix, though. E2's prefix is 712 tokens, so its own
ideal is lower, very roughly ~25 ms (estimate: prefix ideal scaled by 712/968, steps unchanged). By that
measure E2 is about 1.37× its ideal.

### Sweep: what each change bought

All in one session, same TPU, E0 first and last. Device p50 at 10 steps. Parity is the share of the floor
(max_abs / rel_l2).

| Variant | libero p50 | libero parity | droid p50 | droid parity |
|---|---|---|---|---|
| `e0` | 43.14 ms | 56% / 48% | 43.16 ms | 53% / 63% |
| `skip_absent` (skip only) | 35.29 ms (−7.85) | 53% / 56% | 35.33 ms (−7.83) | **109%** / 92%: **FAIL** |
| `siglip_batched` (batch only) | 41.12 ms (−2.02) | 59% / 42% | 41.11 ms (−2.05) | 65% / 52% |
| **`e2`** (both, shipped) | **34.31 ms (−8.83)** | 60% / 54% | **34.29 ms (−8.87)** | 46% / 60% |
| `e0` again | 43.13 ms | same as first | 43.12 ms | same as first |
| E0 run-to-run spread | 0.002 ms | | 0.041 ms | |

- **Skipping the absent slot is most of the gain:** −7.8 ms, all of it in the prefix (29.2 → 21.5 ms).
- **Batching SigLIP is worth −2.0 ms on its own, more than expected** (the plan guessed under 1 ms).
  SigLIP's matmuls see 3× more rows per call, and its weights are read once instead of three times. With the
  skip already in place, it adds −1.0 ms, since only 2 images are left to batch.
- **The denoising steps barely moved** (1.39 → 1.38 ms). The KV cache they read is 26% shorter, but each step
  is dominated by reading the action expert's weights, not the cache.
- Every gain is hundreds of times the session's E0 spread, so all of them are real.

### The `skip_absent` failure on droid

`skip_absent` alone went over droid's max_abs floor (0.278 vs 0.254) on the TPU. Its rel_l2 stayed within
(92%). The shipped `e2`, which also skips the slot, passes both comfortably (46% / 60%), and so does E2 on the
CPU (52% / 77%).

Why this is rounding noise, not a bug:

- A wrong skip would show up in `e2` too, since `e2` runs the same skip code. Instead, `e2` is *closer* to
  openpi than E0 is on droid.
- droid amplifies small rounding differences: its 10-step loop and larger action values give it ~10× libero's
  error, for openpi itself as well (lesson 10 above). The floor is the worst case of openpi's own CPU-vs-TPU
  disagreement. A different matmul shape moves the bf16 rounding, and on one value of one fixture that
  landed just past the line.
- libero, the less sensitive config, passes every variant easily.

What it means: the gate applies to what ships, and `e2` passes on both devices. `skip_absent` on its own
isn't signed off for droid and stays only as a sweep variant. The tolerance wasn't touched.

### Trace (libero, 10 steps)

| | E0 | E2 |
|---|---|---|
| Traced inference | 42.6 ms | 33.8 ms |
| Kernels per call | 6845 | 5530 |
| `fusion` (generic) | 33.1 ms | 25.7 ms |
| `bitcast_add_fusion` | 6.77 ms, 21 kernels | 5.33 ms, 18 kernels |
| All `dynamic-slice` | 1.25 ms | 0.08 ms |
| Device idle per call | 0.001 ms | 0.001 ms |

- **`bitcast_add_fusion` dropped from 21 kernels to 18** once SigLIP became one call. 18 is Gemma's layer count,
  so each of these kernels is most likely one Gemma layer's big prefix matmul fused with its residual add.
  0.30 ms each for ~48 GFLOP at 712 tokens is ~80% of the v5e's peak: real compute, as the E0 trace guessed.
- **The leftover slicing from the E0 trace is gone** (1.25 → 0.08 ms). The 243 slice kernels were per-slot
  SigLIP bookkeeping, and batching removed them.
- **Still no idle time.** Everything left is the model's own work.

### Other measurements

- **Compilation cache:** a second process with a warm cache makes its first call in 0.32–0.37 s instead of
  3.3 s, about 10× faster startup. Per-call latency is identical (same program). It's opt-in
  (`--compile-cache DIR`).
- **First compile is a little slower than E0's** (3.3 s vs 2.5–2.9 s). E2's prefix code has one batched SigLIP
  pass instead of a loop of three, which the compiler handles differently.
- **E0 is still reproducible:** `--variant e0` gives 43.1 ms and the same parity numbers as the E0 run. The
  compiled program differs from the original in one exact step (the image masks are picked with a gather
  instead of slices), so outputs are bit-identical.

### What E2 tells E3

1. **The prefix is now 20.5 ms of 34.2.** The 200-token prompt padding is the next prefix waste. libero's
   prompts are much shorter than 200 tokens, and every padded token still goes through all 18 Gemma layers.
   That's E3's target.
2. **The steps are now 40% of the time** (10 × 1.38 ms) and still ~1.8× their ideal. They're limited by
   reading the action expert's weights at about half the memory bandwidth. That's the memory-bound work the
   spec keeps in scope.
3. **Batching beats looping on the TPU**, even when the math doesn't change. Worth remembering for any other
   repeated call.

### Lessons from E2

1. **Skipping masked work is the cleanest kind of win:** −21% latency, the same answers, nothing removed. It
   needed one config value and a static index.
2. **A shared rule can fail a variant that is fine.** droid's floor is tight enough that a different matmul
   shape can cross it on one value. Judge the shipped combination, and treat an intermediate failure as a
   question to answer, not a result to hide.
3. **Measuring each change alone pays.** The sweep showed batched SigLIP was worth twice the estimate, and it
   caught the `skip_absent` droid result, which a single E2 run would have hidden.
4. **One session, E0 first and last, gives tiny error bars:** 0.002–0.04 ms of spread against gains of 2–9 ms.
5. **Another review before the TPU run paid off.** It found that a re-run would have recorded a warm cache as
   "cold", and that the sweep's first-call time wasn't a compile time.

## E3: prompt length buckets (2026-12-10)

E3 stops running every prompt as 200 tokens. The tokenizer still pads to 200, but the engine cuts the
trailing padding down to the smallest of 32, 64, 128 or 200 tokens that holds the real tokens, before the
call. Each of those 4 lengths is its own compiled program, and `Pi05Engine.warmup()` compiles all of them
before the first request. Code: [engine/models/pi05/buckets.py](../engine/models/pi05/buckets.py) and
`_prepare` / `warmup` in [engine.py](../engine/models/pi05/engine.py). Plan:
[2026-12-08-phase3-e3-prompt-buckets.md](superpowers/plans/2026-12-08-phase3-e3-prompt-buckets.md).

Why it's lossless: padding tokens have mask False. As attention keys they get softmax weight exactly 0, they
come after every real token so they don't change any position, and the denoising steps never read them.
Removing them changes only the matmul shapes. Nothing is removed: any prompt up to 200 tokens still runs (in
the 200 bucket if it needs to), and a trim that would drop a real token raises an error.

Real prompt lengths in the fixtures: `pi05_libero` 14–21 tokens (bucket 32), `pi05_droid` 48–57 (bucket 64;
droid writes the robot state into the prompt). The prefix shrinks from 712 tokens to 544 (libero) and 576
(droid).

Measured on a TPU v5e-1 (`TPU v5 lite`), JAX 0.12.1, project commit `687070d`, the same `LIBTPU_INIT_ARGS`
as E0. TPU tests: 2 of 2 passed.

### Results

| | `pi05_libero` | `pi05_droid` |
|---|---|---|
| Bucket used | 32 | 64 |
| Device p50 / p99 | **30.50 / 30.90 ms** (E2 34.2 / 34.7) | **31.21 / 32.05 ms** (E2 34.2 / 34.5) |
| Change vs E2 | **−3.7 ms (−11%)** | **−3.0 ms (−9%)** |
| Prefix / per step | 16.73 ms / 1.377 ms (E2 20.5 / 1.37) | 17.42 ms / 1.380 ms (E2 20.4 / 1.38) |
| End-to-end p50 / p99 | 33.30 / 34.31 ms (E2 37.2 / 38.7) | 34.19 / 35.27 ms (E2 37.0 / 38.6) |
| TPU parity, worst max_abs / rel_l2 | 0.0092 / 0.0039: 69% / 45% of floor, **pass** | 0.177 / 0.0126: 69% / 53% of floor, **pass** |
| CPU parity, worst max_abs / rel_l2 | 0.0065 / 0.0053: 48% / 61%, pass | 0.112 / 0.0184: 44% / 78%, pass |
| Warmup, cold / warm compilation cache (8 programs) | 26.3 s / 2.39 s | 25.9 s / 2.30 s |
| First call after warmup | 30.4 ms (= a normal call) | 31.2 ms |
| Peak device memory | 6.78 GB (E2 6.73) | 6.78 GB (E2 6.73) |

All the gain is in the prefix (−3.8 ms libero, −3.0 ms droid). The denoising steps didn't move.

### The ≤ 30 ms target

Spec §7: on a v5e-1 with `pi05_libero`, device p50 ≤ 30 ms and p99 ≤ 1.15 × p50.

- **p50: 30.50 ms. Not met, by 0.50 ms (1.7%).**
- p99: 30.90 ms, 1.01 × p50. Met.

The trace below reads 30.0 ms per call, but the trace measures the program run only, while the benchmark
also includes launching it and collecting the result (the same ~0.4–0.5 ms gap as in E0 and E2). The
benchmark is the protocol, so the target stays unmet. The remaining ways to close it are below in
"What E3 tells the next step".

### Sweep: E2, E3, E2 again (one session)

| Variant | libero p50 | libero parity | droid p50 | droid parity |
|---|---|---|---|---|
| `e2` | 34.29 ms | 59% / 53% | 34.26 ms | 46% / 60% |
| **`e3`** | **30.49 ms (−3.80)** | 69% / 45% | **31.15 ms (−3.12)** | 69% / 53% |
| `e2` again | 34.28 ms | same as first | 34.23 ms | same as first |
| E2 run-to-run spread | 0.013 ms | | 0.031 ms | |

The gain is about 300 times the session's own noise for libero and 100 times for droid. `e2` gives the same
times and parity as the E2 run two days earlier, so E2 is still reproducible.

### What one prompt token costs (per-bucket table)

The same request (fixture 0), forced into each bucket from its own up to 200. Device p50, 10 steps.

| Bucket | libero | droid | Added per extra token |
|---|---|---|---|
| 32 | 30.47 ms | | |
| 64 | 31.15 ms | 31.21 ms | 0.021 ms (32 → 64) |
| 128 | 32.65 ms | 32.68 ms | 0.023 ms (64 → 128) |
| 200 | 34.29 ms | 34.28 ms | 0.023 ms (128 → 200) |

- **Each prompt token costs ~0.022 ms (22 µs) on this TPU.** A rough check: one token through Gemma 2B
  (~2 B weights in its 18 layers) is ~4 GFLOP, which takes ~20 µs at the v5e's 197 TFLOP/s peak. So the
  prefix's matmuls run at ~90% of peak, and the extra tokens cost almost exactly their arithmetic.
- **At 200 tokens, E3 is exactly E2** (34.29 vs 34.29 ms). Picking the bucket on the host costs nothing
  measurable on the device.
- **A finer grid wouldn't pay much.** libero's longest prompt is 21 tokens: a 24-token bucket would save
  ~8 × 0.022 ≈ 0.2 ms. droid's longest is 57: a 60-token bucket would save ~0.1 ms. Neighbouring buckets
  differ by 0.7–1.6 ms, and the configs' real lengths sit in the smallest bucket that fits, so the buckets
  stay at (32, 64, 128, 200) (plan Task 5 rule: propose new buckets only if a finer grid pays > 1 ms).
- **Long prompts are now cheap to support.** A 200-token prompt costs ~3.8 ms more than a 20-token one, and
  only for the request that sends it.

### Trace (libero, 10 steps)

| | E2 | E3 |
|---|---|---|
| Traced inference | 33.8 ms | 30.0 ms |
| Kernels per call | 5530 | 5532 |
| `fusion` (generic) | 25.7 ms | 23.2 ms |
| `bitcast_add_fusion` (18 kernels) | 5.33 ms | 4.09 ms |
| `add_add_fusion` (27 kernels) | 1.66 ms | 1.65 ms |
| All `dynamic-slice` | 0.08 ms | 0.07 ms |
| Device idle per call | 0.001 ms | 0.001 ms |

- **`bitcast_add_fusion` shrank by exactly the token ratio:** 4.09 / 5.33 = 0.77, and 544 / 712 = 0.76.
  This fits the E2 trace's reading that these are Gemma's 18 big prefix matmuls (one per layer): they scale
  with the number of prefix tokens.
- **`add_add_fusion` didn't change.** Its 27 kernels match SigLIP's 27 layers, and SigLIP's work (512 image
  tokens) is the same in E2 and E3. That's an inference from the kernel count, not a confirmed mapping.
- **Per denoising step: (30.01 − 17.66) / 9 = 1.37 ms**, the same as E2. The steps read the action expert's
  ~0.62 GB of weights at about 450 GB/s, ~55% of the 819 GB/s peak.
- **Still no idle time.** Everything left is the model's own work.

### Other measurements

- **Warmup replaces the first-call compile.** E2 compiled 2 programs (10 and 1 steps) in ~6.4 s; E3 compiles
  8 (4 buckets × 2 step counts) in ~26 s, about 3.3 s each. With the compilation cache warm it's ~2.3 s for
  all 8. After warmup the first call takes the same time as any other call, so no request ever waits on a
  compile, whichever bucket it lands in.
- **Peak device memory rose by ~49 MB** (6.731 → 6.781 GB). Not looked into. The most likely cause is the
  extra compiled programs and their scratch buffers. It's < 1% of the memory in use.
- **Checkpoint load times** (5.0 s libero, 8.7 s droid cold; droid's warm-cache run took 24 s) vary a lot
  between runs and aren't part of the protocol.

### Where E3 stands against the ideal

The ideal from Phase 1 (~31 ms) assumed the full 968-token prefix. With the same method (primer §2.5) for
E3's work (SigLIP on 2 images = 512 tokens, Gemma on 544 tokens, the same 10 steps), the estimate becomes:

| Stage | Ideal *(estimate)* | Measured | Measured ÷ ideal |
|---|---|---|---|
| Prefix (compute-bound) | ~13 ms (2.6 TFLOP at 197 TFLOP/s) | 16.7 ms | 1.29× |
| 10 denoising steps (bandwidth-bound) | ~7.8 ms (10 × 0.62 GB at 819 GB/s) | 13.8 ms | **1.77×** |
| Total | ~21 ms | 30.5 ms | 1.46× |

The prefix is now close to its ideal and already very efficient per token. The steps have the largest gap
in absolute terms (~6 ms) and relative terms (1.77×).

> **Correction (2026-12-11):** the 0.62 GB per step above leaves out the action expert's adaRMS kernels.
> A step must read ~0.87 GB, and the trace shows it moving 0.90 GB at ~660 GB/s. The steps' ideal is
> ~10.6 ms (1.31×), not ~7.8 ms (1.77×). See [Denoising step breakdown](#denoising-step-breakdown-2026-12-11).

### What E3 tells the next step

> **Correction (2026-12-11):** item 2's "~4.9 ms from faster streaming" doesn't hold. The step already
> streams at ~660 GB/s; it reads more bytes than assumed. See [Denoising step breakdown](#denoising-step-breakdown-2026-12-11).

1. **The prefix has little lossless work left to remove.** It runs only real camera slots and (nearly) only
   real prompt tokens, at ~90% of peak per token. The remaining 3.7 ms gap to its ideal is spread over
   SigLIP, attention and the norms.
2. **The denoising steps are now the biggest target: 13.8 ms, 45% of the time, 1.77× their ideal.** Each
   step reads the action expert's weights at ~450 GB/s. Phase 2 measured ~700 GB/s as this TPU's practical
   streaming rate. At that rate a step would take ~0.89 ms, saving ~4.9 ms in total and taking libero to
   roughly 25–26 ms *(estimate)*, well under the target, with the same numerics. That's the
   memory-bandwidth work the spec keeps in scope (§8: memory first, quantization deferred).
3. **Before writing any kernel, trace one step in detail.** The question is which of the step's ~450
   kernels ((5532 − 1453) / 9 from the trace) read the weights slowly, and whether the time goes to the big matmuls or to the many small ops
   between them (norms, RoPE, adaRMS gating, dtype conversions). Phase 2's lesson applies: XLA is hard to
   beat on plain matmuls, so look for what XLA does wastefully first.

### Lessons from E3

1. **Padding is the same kind of waste as a blank camera.** Both are masked tokens that every layer still
   processes. Spotting "masked but still computed" is a reliable way to find lossless wins.
2. **Fixed shapes are the price of compiled code, and buckets are the compromise.** One shape wastes work;
   one shape per length compiles all the time. A few buckets, all compiled at startup, get almost all of the
   gain with no compile ever on the request path.
3. **Measure the cost curve, not just the endpoint.** The per-bucket table gave a clean number (22 µs per
   token), showed the prefix runs near peak, and settled the bucket question with data.
4. **A step that "does nothing" at its largest setting is a free control.** E3 at bucket 200 matching E2 to
   0.01 ms proved the bucketing machinery adds no device cost.
5. **Report the target honestly.** 30.50 ms is within 2% of 30 ms, and the trace's 30.0 ms would look like a
   pass, but the protocol measures what a caller sees. The step after E3 has a clear path to close the gap.
6. **Keep old variants runnable.** The E2 Colab script had to name its sweep variants explicitly once E3
   changed the defaults; otherwise it would have quietly run the wrong comparison.

## Denoising step breakdown (2026-12-11)

E3 left this question open: why does one denoising step take 1.37 ms when reading its weights should take
~0.76 ms? This section answers it from the E3 libero trace (TPU v5e, JAX 0.12.1, commit `687070d`, recorded
2026-12-10). No new TPU run was needed. Plan:
[2026-12-11-phase3-step-breakdown.md](superpowers/plans/2026-12-11-phase3-step-breakdown.md). Tool:
[engine/bench/step_breakdown.py](../engine/bench/step_breakdown.py). Result:
[tpu-v5-lite-pi05_libero-e3-step-breakdown.json](../results/phase3/tpu-v5-lite-pi05_libero-e3-step-breakdown.json).

**Method.** In the compiled program, the 18-layer scan of the action expert is a `while` op that runs once per
denoising step: 10 times per inference, 50 times in the 5 traced calls. The tool takes every op inside those
50 runs and groups them by the `gemma.py` line that produced them. Every TPU op in the trace carries its
device time and `bytes_accessed`. That's XLA's cost-model count of HBM bytes read and written, not a
hardware counter.

### One step, in total

| | Value |
|---|---|
| Trace time per step | **1.366 ms** (the 10-step − 1-step split gives 1.372 ms: they agree) |
| Ops per step | 432 |
| Bytes moved per step | **901.8 MB** |
| Average rate | **660 GB/s**: 81% of the 819 GB/s peak, 94% of the ~700 GB/s Phase 2 reached |
| Byte budget (what a step must read) | 865.9 MB: measured ÷ budget = 1.04 |
| Ideal time at 819 GB/s / at 700 GB/s | 1.057 ms / 1.237 ms (measured ÷ ideal = 1.29× / 1.10×) |

**The step isn't reading its weights slowly.** It moves 0.90 GB, not 0.62 GB, at close to the rate this chip
really streams at. The old "~450 GB/s" was 0.62 GB divided by the step's time. The byte count was wrong, not
the speed.

### Where the bytes and the time go

| Group (lines in `gemma.py`) | Budget | Measured | Time per step | Share | Rate |
|---|---|---|---|---|---|
| MLP: gate, up, down (113, 114) | 453.0 MB | 457.7 MB | 0.654 ms | 47.9% | 700 GB/s |
| adaRMS: `cond @ kernel` and the norm (59–62) | 233.0 MB¹ | 228.4 MB | **0.382 ms** | **28.0%** | 597 GB/s |
| Attention projections: q, kv, o (85, 86, 106) | 169.9 MB | 181.3 MB² | 0.300 ms | 21.9% | 605 GB/s |
| Attention over the KV cache (102, 104, 166) | 10.0 MB | 32.3 MB³ | 0.016 ms | 1.1% | |
| RoPE (73–78) and unattributed | — | 2.1 MB | 0.014 ms | 1.1% | |

1. 226.7 MB for the 36 norms inside the layers and 6.3 MB for the final norm. The final norm runs after the
   scan, so it falls outside the measured window.
2. The `o` projection's kernel is fused with the residual add and the next norm's statistics, which move a
   few more MB.
3. XLA counts 20 MB for slicing each layer's KV cache out of the stacked cache (line 166), but those ops take
   3 µs in total, a "rate" of 6,400 GB/s, faster than HBM can go. The slice must be a view that moves
   almost nothing. Cost-model bytes are an upper bound for ops like this.

- **Every group with real weight traffic runs at 600–700 GB/s.** The small ops (RoPE, the norm's reductions,
  the split) run at under 300 GB/s, but together they take 0.04 ms per step (3%). They don't matter.
- **Faster streaming alone can win little.** At 700 GB/s the step would take 1.237 ms, which is 0.13 ms per
  step or ~1.3 ms per inference.
- **The adaRMS kernels are 25% of the bytes and 28% of the time.** Each of the 18 layers has two adaRMS norms.
  Each multiplies the time embedding `cond` [1, 1024] by a [1024, 3072] kernel to get the scale, shift and
  gate for that layer. Reading those kernels costs 0.358 ms of every step (line 59).

### Corrected ideal for E3

| Stage | Ideal *(estimate)* | Measured (E3 benchmark) | Measured ÷ ideal |
|---|---|---|---|
| Prefix | ~13 ms | 16.7 ms | 1.29× |
| 10 denoising steps | ~10.6 ms (10 × 0.866 GB at 819 GB/s), was ~7.8 ms | 13.8 ms | **1.31×**, was 1.77× |
| Total | ~23.6 ms, was ~21 ms | 30.5 ms | 1.29× |

### What this tells the next step

**An open question for the user: precompute the adaRMS modulation.** *(Done as E9, below: −3.7 ms on
both configs, parity unchanged.)* The modulation (`cond @ kernel + bias`)
depends only on the timestep `t`, through the time MLP. It doesn't depend on the images, the prompt or the
noisy actions. The `t` values are fixed by `num_steps`: 1.0, 0.9, …, 0.1 for 10 steps. So every request
computes the same 10 × 37 modulation vectors, reading 0.23 GB of kernels per step to do it.

- **What a fix would do.** Compute the table once per compiled step count (10 steps × 37 norms × 3072 values
  ≈ 2.3 MB in bf16) when the engine loads. Each step then reads its row.
- **Estimated gain.** Up to 0.358 ms per step, ~3.6 ms per inference: libero ~30.5 → ~27 ms *(estimate)*,
  under the 30 ms target. The norm itself (line 61) stays.
- **Lossless?** It should be: the same ops and dtypes would produce the table, and the next plan would prove it
  with the §7.3 parity rule.
- **No feature loss:** any `num_steps` still works (each compiled step count gets its own table), and nothing
  about the inputs changes.
- **Memory:** device memory goes up by a few MB, or down if the adaRMS kernels can then be dropped from the
  device (they would only be read once, at load).

## E9: precomputed adaRMS modulation (2026-12-11)

E9 stops reading the adaRMS kernels on every denoising step. For a given step count, the engine computes
every modulation the loop will need (`cond @ kernel + bias` for each of the 37 adaRMS norms, at each of the
loop's times) once, with its own small jitted program, and passes the table into the compiled program as an
argument. Each step then reads its row of 37 × 3072 values instead of 37 kernels of [1024, 3072]. Code:
`time_schedule`, `adarms_table` and `sample_actions` in [model.py](../engine/models/pi05/model.py), the
`modulation` path in `suffix_forward` ([gemma.py](../engine/models/pi05/gemma.py)), `Pi05Engine._table`
([engine.py](../engine/models/pi05/engine.py)). Plan:
[2026-12-11-phase3-e9-precomputed-adarms.md](superpowers/plans/2026-12-11-phase3-e9-precomputed-adarms.md).

Why it's lossless: the modulation depends only on the timestep, through the time MLP; the images, the
prompt and the noisy actions never reach it. The timesteps are fixed by `num_steps`. The table replays the
loop's float32 running sum exactly (for 10 steps the third time is 0.79999995, not 0.8), and it is built by
the same functions, with the same dtypes and shapes, that the loop used. Nothing is removed: any step count
works, each with its own table (~0.23 MB per step), built during `warmup()`. A test runs E9 with every
adaRMS kernel replaced by NaN and gets the same actions, so the program doesn't read them at all.

Measured on a TPU v5e-1 (`TPU v5 lite`), JAX 0.12.1, project commit `f0ecba1`, the same `LIBTPU_INIT_ARGS`
as E3. TPU tests: 2 of 2 passed.

### Results

| | `pi05_libero` | `pi05_droid` |
|---|---|---|
| Bucket used | 32 | 64 |
| Device p50 / p99 | **26.79 / 27.05 ms** (E3 30.50 / 30.90) | **27.39 / 27.62 ms** (E3 31.21 / 32.05) |
| Change vs E3 | **−3.71 ms (−12%)** | **−3.82 ms (−12%)** |
| Prefix / per step | 16.77 ms / 1.001 ms (E3 16.73 / 1.377) | 17.39 ms / 1.000 ms (E3 17.42 / 1.380) |
| End-to-end p50 / p99 | 29.80 / 31.47 ms (E3 33.30 / 34.31) | 30.15 / 30.60 ms (E3 34.19 / 35.27) |
| TPU parity, worst max_abs / rel_l2 | 0.0092 / 0.0039: 69% / 45% of floor, **pass** (= E3) | 0.177 / 0.0126: 69% / 53% of floor, **pass** (= E3) |
| CPU parity, worst max_abs / rel_l2 | 0.0065 / 0.0053: 48% / 61%, pass (= E3) | 0.112 / 0.0184: 44% / 78%, pass (= E3) |
| Warmup, cold / warm compilation cache (8 programs + 2 tables) | 26.6 s / 2.31 s | 25.7 s / 3.94 s |
| First call after warmup | 26.8 ms (= a normal call) | 27.3 ms |
| Peak device memory | 6.780 GB (E3 6.781) | 6.780 GB (E3 6.781) |

- **All the gain is in the denoising steps: −0.376 ms per step (libero), −0.380 (droid).** The plan
  estimated −0.358 ms per step and ~−3.6 ms per inference; the measured gain is ~4% larger (see the
  trace below for why). The prefix didn't move.
- **The worst-case parity numbers are identical to E3's, on TPU and CPU, to every printed digit.** The
  table reproduces the values the loop computed.
- **Peak device memory didn't change** (−0.8 MB). The tables are ~2.5 MB for the 1- and 10-step programs,
  and the adaRMS kernels stay on the device because E3 shares the same params (see "Not done" below).

### The ≤ 30 ms target: met

Spec §7: on a v5e-1 with `pi05_libero`, device p50 ≤ 30 ms and p99 ≤ 1.15 × p50.

- **p50: 26.79 ms. Met, with 3.2 ms (11%) to spare.**
- p99: 27.05 ms, 1.01 × p50. Met.
- droid, which the target doesn't name, is also under: 27.39 ms.

Every step that got here is lossless: the engine gives openpi's answers within the noise floor, for both
configs, on CPU and TPU.

### Sweep: E3, E9, E3 again (one session)

| Variant | libero p50 | libero parity | droid p50 | droid parity |
|---|---|---|---|---|
| `e3` | 30.52 ms | 69% / 45% | 31.16 ms | 69% / 53% |
| **`e9`** | **26.77 ms (−3.74)** | 69% / 45% | **27.42 ms (−3.75)** | 69% / 53% |
| `e3` again | 30.51 ms | same | 31.20 ms | same |
| E3 run-to-run spread | 0.007 ms | | 0.042 ms | |

The gain is ~500 times the session's noise for libero and ~90 times for droid. `e3` reproduces the E3 run
of 12-10 (30.49 / 31.15 ms then).

**Per-bucket (libero, fixture 0, 10 steps):** 26.77 / 27.42 / 28.98 / 30.47 ms at 32 / 64 / 128 / 200
tokens, against E3's 30.47 / 31.15 / 32.65 / 34.29. The gain is the same 3.7–3.8 ms in every bucket, and a
prompt token still costs ~0.020–0.024 ms. E9 changes the steps, not the prefix.

### Trace (libero, 10 steps)

| | E3 | E9 |
|---|---|---|
| Traced inference | 30.0 ms | 26.25 ms |
| Traced inference, 1 step | 17.66 ms | 17.27 ms |
| Per step, (10-step − 1-step) ÷ 9 | 1.372 ms | 0.998 ms |
| Kernels per call | 5532 | 4520 |
| `fusion` (generic) | 23.2 ms | 19.7 ms |
| `bitcast_add_fusion` (18, Gemma prefix) | 4.09 ms | 4.11 ms |
| `add_add_fusion` (27, SigLIP) | 1.65 ms | 1.65 ms |

The trace folder held two profiles (10:55 and 11:38 UTC). The step breakdown used the 11:38 one, the same
run as the trace summary JSON.

**One step, from the step breakdown**
([tpu-v5-lite-pi05_libero-e9-step-breakdown.json](../results/phase3/tpu-v5-lite-pi05_libero-e9-step-breakdown.json)):

| Group | E3: bytes / time per step | E9: bytes / time per step | E9 rate | E9 share |
|---|---|---|---|---|
| MLP: gate, up, down | 457.7 MB / 0.654 ms | 457.7 MB / 0.654 ms | 700 GB/s | 65.8% |
| Attention projections: q, kv, o | 181.3 MB / 0.300 ms | 181.3 MB / 0.301 ms | 602 GB/s | 30.3% |
| adaRMS (kernels + norm) | 228.5 MB / 0.382 ms | **1.0 MB / 0.008 ms** | | 0.8% |
| Attention over the KV cache | 32.3 MB / 0.015 ms | 32.3 MB / 0.016 ms | | 1.6% |
| RoPE and unattributed | 2.1 MB / 0.014 ms | 2.1 MB / 0.014 ms | | 1.5% |
| **Step** | **901.8 MB / 1.366 ms, 660 GB/s, 432 ops** | **674.3 MB / 0.993 ms, 679 GB/s, 342 ops** | | |

- **The adaRMS group lost 0.374 ms per step:** the 0.358 ms of kernel reads the plan counted, plus
  0.016 ms from the norm's own ops (0.024 → 0.008 ms). That's why the gain beat the estimate. Why the norm's
  ops got cheaper wasn't looked into; they now take a row of the table instead of a fresh matmul result.
- **Every other group is unchanged to within 1 µs.** E9 removed exactly what it targeted.
- `budget_ratio` reads 0.78 because the tool's byte budget still counts the adaRMS kernels (233 MB). Without
  them the budget is 632.9 MB, and the step moves 1.07× that (the same o-projection and KV-slice overcount
  as in E3). The tool was left as is: the E3 budget is what E9 is compared against.

### Where E9 stands against the ideal

Same method as the step breakdown: prefix compute-bound at 197 TFLOP/s, each step bandwidth-bound on
the 632.9 MB it must read now.

| Stage | Ideal *(estimate)* | Measured (E9 benchmark) | Measured ÷ ideal |
|---|---|---|---|
| Prefix | ~13 ms | 16.8 ms | 1.29× |
| 10 denoising steps | ~7.7 ms (10 × 0.633 GB at 819 GB/s) | 10.0 ms | 1.29× (1.11× at 700 GB/s) |
| Total | ~20.7 ms | 26.8 ms | 1.29× |

### What E9 tells the next step

1. **The step is now at the streaming limit.** Two thirds of it is the MLP, at 700 GB/s: the rate Phase 2
   reached and the practical limit for this chip. The attention projections run at ~600 GB/s; moving them
   to 700 would save ~0.04 ms per step, ~0.4 ms per inference. Getting the whole step to 700 GB/s would save
   ~0.9 ms per inference. Lossless headroom in the steps is now under 1 ms.
2. **The prefix is 1.29× its ideal (~3.8 ms), and earlier measurements say it already runs near peak per
   token** (E3's 22 µs per token). What's left there is spread across SigLIP, attention and the norms.
3. **Host time is now the largest lossless gap:** end-to-end is 29.8 ms against 26.8 ms on the device, so
   ~3.0 ms per request goes to preprocessing, transfer and postprocessing on the host. It's outside the
   spec's device target, but it's what a robot waits for.
4. **E8 (attention review) looks small:** attention over the KV cache is 1.6% of a step (0.016 ms). That's
   a reason to defer it, for the user to decide.
5. **The bigger remaining wins all change numerics:** quantizing the action expert (E4/E5) or fewer steps
   (E6). Both stay deferred (spec §8) unless the user brings them back.

**Not done:** freeing the adaRMS kernels (0.23 GB) from device memory once the tables are built. E3 and
older variants still need them, and engines share one copy of the params. It could be a follow-up for an
E9-only deployment; at batch size 1 memory isn't the limit (6.8 of 16 GB in use).

### Lessons from E9

1. **"Same for every request" is the same kind of waste as "masked".** E2 and E3 removed work no valid token
   used; E9 removed work whose answer never changes between requests. Both are free once you see them.
2. **The byte budget found it, not the clock.** E3's 1.37 ms step looked like slow streaming. Counting bytes
   showed a 0.23 GB read no estimate had included, and removing it gave 27% of the step back.
3. **Replay the computation, don't reconstruct it.** The table uses the loop's exact float32 times
   (0.79999995, not 0.8) and the loop's own functions. The parity numbers came out identical to E3's.
4. **Make the fallback impossible, not just unlikely.** E9 raises if the table is missing or built for a
   different step count, rather than silently reading the kernels again or reusing a row: JAX doesn't fail on
   an out-of-range index, it clamps.
5. **A test that poisons the inputs proves absence.** Parity shows E9 is close to E3; the NaN-kernel test
   shows the program never reads the kernels at all.

