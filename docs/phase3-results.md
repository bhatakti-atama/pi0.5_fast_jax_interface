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
