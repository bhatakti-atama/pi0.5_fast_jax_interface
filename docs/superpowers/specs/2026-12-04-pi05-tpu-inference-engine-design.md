# π0.5 TPU inference engine — design

Date: 2026-12-04
Status: approved. Phase 1 complete (2026-12-05, results in [docs/phase1-baseline.md](../../phase1-baseline.md)); Phase 2 complete for Labs 1–2 (2026-12-07, results in [docs/phase2-lab.md](../../phase2-lab.md); Lab 3 deferred); Phase 3 in progress: E0 done (2026-12-07), E1 folded into E2, E2 done (2026-12-08), E3 done (2026-12-10; libero 30.5 ms p50, 0.5 ms over the target); results in [docs/phase3-results.md](../../phase3-results.md).
Background reading: [docs/primer.md](../../primer.md) (terms used here are defined there)

## 1. Intent

Build an open-source, low-latency inference engine for Physical Intelligence's
π0.5 (openpi, JAX version), targeting Google Cloud TPUs at **batch size 1**:
one robot sends one observation and gets one action chunk back as fast and as
consistently as possible. Later, extend it to other VLAs and world-action models.

Why:
- The end use is a quadruped robot that calls a cloud TPU over the network. The
  exact role (high-level planner over a walking controller vs. arm control) is
  deliberately undecided, so success for now is **the lowest and steadiest
  latency**: p50 and p99 in ms.
- Learning is a first-class goal. The builder is new to JAX, XLA, Pallas and
  accelerator performance. The phases are ordered so each one teaches what the
  next one needs.

## 2. Goals, non-goals, anti-goals

**Goals**
- Reproducible baseline numbers for stock openpi π0.5 on an RTX 3080 and a TPU.
- An engine that matches openpi's outputs within a measured tolerance, then
  beats its latency on TPU by stacking verified optimizations.
- A benchmark harness that can't fool itself (compile time excluded,
  `block_until_ready`, fixed inputs, p50/p99).
- Hands-on Pallas skills through a small lab before touching the real model.

**Non-goals (for now)**
- Training or fine-tuning.
- Batching and throughput (many robots per TPU).
- Fast kernels for the RTX 3080. It's for learning, prototyping and accuracy
  checks; performance numbers that count come from TPUs.
- PyTorch.
- Robot integration and the network/server layer (openpi's websocket server
  covers this when needed).
- Other models (the code layout should make them possible later; see §5).

**Anti-goals: this fails even if it gets faster when…**
- …the robot behaves worse. A lossy change (quantization, fewer denoising
  steps) that hasn't passed the task-level check (§7.3) doesn't ship as a
  default.
- …the numbers can't be trusted: compile time included, async timing, changing
  inputs, cherry-picked runs.
- …the engine becomes a fork of openpi, or TPU-specific code spreads so that
  adding another model means rewriting it.

## 3. Constraints

- **Hardware:** RTX 3080 (10 GB) on Pop!_OS; Colab TPU (Phase 1 ran on a v5e-1,
  16 GB HBM, 128 MiB VMEM; Colab also offers v6e-1 on the user's plan; availability
  varies); Google TRC later (generation unknown: likely v4, v5e or v6e).
- **openpi pins `jax[cuda12]==0.5.3`** and Python ≥ 3.11. openpi officially
  supports Ubuntu 22.04. Pop!_OS is Ubuntu-based; Phase 1 confirmed it works.
- **Pallas on the 3080 lowers through Triton, not Mosaic.** TPU-only concepts
  (VMEM scratch buffers, memory spaces, DMA, `dimension_semantics`) can only be
  checked on a real TPU or in interpret mode.
- **Colab sessions are temporary** and get disconnected. Anything worth keeping
  (results, traces) has to be copied out each session.
- Checkpoints download from `gs://openpi-assets` to `~/.cache/openpi`. Each is
  ~12.4 GB of **float32** weights. On the 10 GB 3080 they must be cast to bf16 on
  the CPU before moving to the GPU (Phase 1, `reference/openpi_runner.py`).

## 4. Architecture and bottleneck map (what the engine is up against)

### 4.1 One inference pass in openpi today

From `src/openpi/models/pi0.py::sample_actions` (π0.5 = `Pi0Config(pi05=True)`):

1. **Preprocess** (on device, inside `jit`): resize/normalize images, tokenized
   prompt + discretized state.
2. **Prefix:** SigLIP So400m/14 encodes **3** image slots × 256 tokens (blank
   slots are zero images with mask=False *but still computed*) + up to **200**
   text tokens (padded) → ~968 tokens through Gemma 2B (18 layers, width 2048,
   MLP 16,384, MQA 8q/1kv, head size 256) → KV cache (~18 MB).
3. **Suffix loop:** `jax.lax.while_loop` with a float time condition, 10 steps
   (`num_steps=10`). Each step: embed `action_horizon` noisy action tokens +
   time conditioning (adaRMS) → action expert `gemma_300m` (18 layers, width
   1024, MLP 4096) attending to the cached prefix → velocity → Euler step.
4. Output `(1, action_horizon, 32)` actions; host-side transforms
   unnormalize and slice to the robot's action size.

Shapes for the checkpoints we'll use:

| Config | Real cameras | Action horizon (suffix tokens) |
|---|---|---|
| `pi05_libero` | 2 (+1 blank) | 10 |
| `pi05_droid` | 2 (+1 blank) | 15 |
| `Pi0Config(pi05=True)` default | 3 | 50 |

### 4.2 Where the time should go (estimates, then Phase 1 measurements)

| Stage | Work | Bound by | 3080 ideal | v5e ideal | v6e ideal |
|---|---|---|---|---|---|
| Prefix | ~4.5 TFLOP, ~4.8 GB weights | compute | ~76 ms | ~23 ms | ~5 ms |
| Suffix ×10 | ~0.62 GB weights per step → 6.4 GB (**2026-12-11: ~0.87 GB with the adaRMS kernels; 0.90 GB measured**) | memory bandwidth | ~8 ms | ~8 ms | ~4 ms |
| Overheads | op launches, loop control, host↔device copies, preprocessing | latency | ? | ? | ? |

Measured in Phase 1 (stock openpi, `pi05_libero`, device p50; details in
[docs/phase1-baseline.md](../../phase1-baseline.md)):

| Stage | 3080 measured | ÷ ideal | v5e measured | ÷ ideal |
|---|---|---|---|---|
| Prefix | 120.6 ms | 1.6× | 36.7 ms | 1.6× |
| Suffix ×10 | 40.8 ms | 5.1× | 16.0 ms | 2.1× |
| Total | 161.4 ms | 1.9× | 52.7 ms | 1.7× |

### 4.3 Waste and bottlenecks found in the code

| # | Finding | Type | Fix direction |
|---|---|---|---|
| B1 | Blank camera slots still run through SigLIP and add 256 prefix tokens each (both shipped π0.5 fine-tunes have one) | wasted compute (~25% of prefix FLOPs) | compile the camera count statically and skip blank slots |
| B2 | Prompt always padded to 200 tokens | wasted compute | length buckets (e.g. 48/96/200), each precompiled |
| B3 | Action expert re-reads ~0.62 GB of bf16 weights on every one of 10 steps, for only 10–50 tokens (2026-12-11: ~0.87 GB; 0.23 GB of it is adaRMS kernels whose output depends only on the timestep) | memory bandwidth | weight-only INT8/INT4 (W8A16/W4A16) |
| B4 | 10 sequential denoising steps | latency, serial | fewer steps (lossy; must pass task check); fixed-trip loop to cut loop overhead |
| B5 | `while_loop` with a data-dependent float condition: trip count unknown at compile time | overhead, blocks unrolling | fixed 10-step `fori_loop`/`scan`, optionally unrolled |
| B6 | Prefix is compute-bound on bf16 MXUs | compute | INT8 activations + weights (W8A8) on v5e/v6e int8 MXUs (~2× peak); highest accuracy risk |
| B7 | openpi's `policy_timing.infer_ms` stops the timer without `block_until_ready`, so it measures dispatch, not execution. **Confirmed in Phase 1:** ~26 ms low on the 3080; 0.25 ms for a 52.7 ms inference on the v5e | measurement | our harness blocks explicitly |
| B8 | *Found in Phase 1 traces.* Slicing ops take ~22% of device time: `dynamic-slice` 11.6 ms over 558 launches per inference on the v5e; `MemcpyD2D` + `loop_slice_fusion` ~34 ms on the 3080 (559 slice launches). Hypothesis: each layer's weights are sliced out of stacked parameter arrays inside the layer loop, so weights are read twice | wasted memory traffic | E1: check the HLO for `dynamic-slice` of weight stacks; try per-layer weights or an unrolled layer loop |

What doesn't help: keeping the action expert's weights on chip across steps.
0.62 GB (bf16) or even ~0.16 GB (INT4) is bigger than v5e's 128 MiB VMEM.
"Fusing the 10-step loop" can only save overhead, not weight reads.

## 5. Approaches considered

1. **Patch openpi in place** (fork, swap kernels into `pi0.py`/`gemma.py`).
   Fastest first speedup, but tangles the engine with training code and
   upstream merges, and doesn't extend to other models.
2. **Separate engine package, with openpi as reference and checkpoint
   source.** ← **chosen** (builder's recommendation; the user handed over this
   call). A lean, inference-only reimplementation of the π0.5 forward pass that
   loads openpi's checkpoints. Every change is checked against openpi's own
   outputs. More setup up front, but every line is understood, and other VLAs
   become new model files instead of new forks.
3. **Clean-room rewrite** with no openpi at all. Weeks of checkpoint/tokenizer
   work before learning anything about performance, and you'd still need
   openpi to check correctness.

**How 2 relates to openpi (decided):** the engine does **not** import openpi
at runtime. openpi runs in its own environment, pinned to its JAX 0.5.3, and
produces **golden fixtures**: saved inputs + fixed noise + outputs (`.npz`)
plus the tokenized prompts. The engine lives in its own `uv` environment, free
to use a newer JAX with the latest Pallas features. It reads the orbax
checkpoint directly and is validated against the fixtures. This avoids being
locked to one JAX version and keeps the engine free of training code.

### Repository layout (decided)

```
pi0.5_fast_jax_interface/
  docs/                 primer, specs, plans, phase write-ups
  third_party/openpi/   pinned clone (commit hash recorded); its own uv env
  reference/            scripts that run stock openpi: baseline bench, fixture generation
  engine/               the engine package (own pyproject, own uv env)
    models/pi05/        π0.5-specific: config, weight mapping, forward pass
    kernels/            model-agnostic Pallas kernels (quantized matmul, ...)
    bench/              benchmark harness
  lab/                  Phase 2 Pallas toy lab (own uv env, latest JAX)
  results/              JSON results, traces (large traces git-ignored), notes
```

## 6. Benchmark protocol (applies to every phase)

- **Inputs:** fixed fixture observations (real frames, not random noise) and a
  fixed noise tensor.
- **Warmup:** discard the first call (compile) + 5 more.
- **Timing:** ≥200 timed calls, each ending with `block_until_ready()`. Report
  p50, p90, p99, max and mean, in ms.
- **Two views:** *device* (the jitted function alone, inputs already on device)
  and *end-to-end* (numpy observation in → numpy actions out, including
  transfers and transforms).
- **Stage split:** prefix-only cost, and per-denoising-step cost. These come
  from timing `num_steps=1` vs `num_steps=10`:
  per-step ≈ (t10 − t1) / 9; prefix ≈ t1 − per-step.
- **Metadata saved with every result:** device kind, JAX/jaxlib version, git
  commit of engine and openpi, config name, XLA flags, date.
- **Output:** `results/<phase>/<device>-<config>-<label>.json` + an optional
  profiler trace.

## 7. Phases

### Phase 1 — Baseline: stock openpi on the 3080 and a TPU

Goal: real numbers to replace §4.2's estimates, a profile showing where time
goes, and golden fixtures for all later correctness checks.

Steps:
1. Install `uv`. Clone openpi into `third_party/openpi` with
   `--recurse-submodules`, record the commit. Run
   `GIT_LFS_SKIP_SMUDGE=1 uv sync` and `GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .`.
2. Check JAX sees the GPU: `uv run python -c "import jax; print(jax.devices())"`.
3. Download `pi05_libero` (primary: it has a simulator benchmark for task-level
   checks later) and `pi05_droid` (second shape) via
   `openpi.shared.download.maybe_download`.
4. Run one inference with `XLA_PYTHON_CLIENT_PREALLOCATE=false` using
   `policy_config.create_trained_policy` and a fixture observation. Confirm the
   output shape and record peak device memory
   (`jax.devices()[0].memory_stats()`).
5. `reference/bench_openpi.py`: apply the §6 protocol to openpi's jitted
   `sample_actions` (device view) and to `policy.infer` (end-to-end view),
   including the stage split. Check whether openpi's own `infer_ms` agrees with
   the blocked timing (B7).
6. Capture a `jax.profiler` trace of 5 steady-state calls. Open it in Perfetto
   (ui.perfetto.dev) or XProf/TensorBoard. Write down: prefix vs. suffix time,
   the top 10 kernels by total time, and idle gaps between kernels.
7. `reference/make_fixtures.py`: collect ~32 real observations (LIBERO
   simulator frames for `pi05_libero`; DROID example data for `pi05_droid`),
   fixed noise per observation, and save inputs, tokenized prompts and outputs
   to `.npz`.
8. Repeat steps 4–7 on Colab TPU. First record which TPU you got
   (`jax.devices()`), then install openpi with `jax[tpu]==0.5.3` instead of the
   CUDA build. Copy results and traces out before the session ends.
9. Measure the **noise floor**: the difference between openpi's outputs on GPU
   vs. TPU for the same fixtures (max abs error and relative L2). This is how
   far two "correct" implementations can disagree, and it sets the parity
   tolerance in Phase 3.
10. Write `docs/phase1-baseline.md`: measured vs. estimated tables, top
    kernels, gaps, surprises.

**Definition of done** (all met 2026-12-05):
- [x] p50/p99 (device and end-to-end) for `pi05_libero` and `pi05_droid` on the
      3080 and on a Colab TPU, saved as JSON with metadata.
- [x] Prefix vs. per-step split on both devices.
- [x] One trace per device, with the top-kernel table in the write-up.
- [x] Golden fixture files for both configs, from both devices.

As built, step 7 used real LIBERO frames from the LeRobot dataset
(`physical-intelligence/libero`), not simulator captures, and the DROID fixtures
reuse those frames (see §8b). Other differences from the plan are listed in the
[Phase 1 plan](../plans/2026-12-04-phase1-baseline.md#as-built-notes).
- [ ] Noise-floor numbers recorded.
- [ ] Write-up compares measured numbers to §4.2 and names the 3 largest gaps.

### Phase 2 — Pallas toy lab

**Status:** Labs 1 and 2 done on the RTX 3080 and a TPU v5e (DoD met; [docs/phase2-lab.md](../../phase2-lab.md)). Lab 3 deferred by the user (§8). As-built differences: [Phase 2 plan](../plans/2026-12-06-phase2-pallas-lab.md#as-built-notes).

Goal: learn grids, `BlockSpec`, on-chip tiling and honest kernel benchmarking
on problems small enough to understand fully. Lab environment: its own `uv`
env with current JAX (`jax[cuda12]` locally, `jax[tpu]` on Colab).

Every lab exercise follows the same loop:
1. pure-`jnp` reference,
2. Pallas kernel,
3. correctness test vs. the reference (also in `interpret=True` mode),
4. benchmark vs. the XLA version with the §6 rules,
5. report achieved GB/s or TFLOP/s as % of the chip's peak (roofline),
6. sweep block sizes and explain the curve in a short notes file.

**Lab 1 — tiled elementwise op.** Fused `y = gelu(x * scale + bias)` on large
bf16 arrays (e.g. 64M elements). Teaches: kernel body, refs, 1-D/2-D grids,
`BlockSpec` index maps, interpret mode. Memory-bound by design.
- DoD: passes vs. reference; ≥70% of peak bandwidth on the 3080; runs on Colab
  TPU with a block-size sweep table for both; notes explain why too-small and
  too-large blocks are slower.

**Lab 2 — tiled matmul.** `C = A @ B` with a reduction (K) grid axis and an
accumulator (on TPU: a VMEM scratch buffer with
`dimension_semantics=("parallel","parallel","arbitrary")`). Benchmark on real
π0.5 shapes:
- prefix MLP: `(968×2048) @ (2048×16384)`, compute-bound,
- suffix MLP: `(16×1024) @ (1024×4096)`, memory-bound.
- DoD: correct within bf16 tolerance; for each shape × device, report % of
  `jnp.dot` speed and % of roofline; notes explain the results using the
  intensity math from primer §2.2 (one shape compute-bound, the other
  memory-bound).

**Lab 3 — weight-only quantized matmul (deferred, see §8).** Int8 first (W8A16), then int4 packed
two per byte (W4A16), with per-group scales (group size 128). Dequantize inside
the kernel, multiply in bf16. Activation rows M ∈ {10, 15, 50}, weight shapes
from the action expert (`1024×4096`, `4096×1024`, `1024×2048`, `2048×1024`).
Compare against (a) XLA bf16 matmul and (b) XLA "dequantize, then matmul".
- DoD: matches the dequantize-then-matmul reference within bf16 rounding;
  on Colab TPU, W8A16 ≥1.5× and W4A16 ≥2× faster than the bf16 XLA matmul at
  M ≤ 50, or a notes write-up explaining from the trace why not; the 3080
  (Triton) version is correct (speed reported, not gated).

### Phase 3 — the engine and the TPU optimization roadmap

Every step follows the same verification rules:

**7.3 Verification rules**
- **Lossless changes** (same math, different code or order): on the same
  device, engine outputs must stay within the Phase 1 noise floor of openpi's
  golden outputs, across all fixtures.
- **Lossy changes** (quantization, fewer steps, int8 activations):
  1. report action error vs. golden (max abs, relative L2, per action
     dimension);
  2. **task-level check:** LIBERO simulator success rate with `pi05_libero`
     (all 4 suites; episode count chosen so the comparison is meaningful),
     within **2 percentage points** of the unmodified engine. This runs on the
     3080 using a pure-`jnp` reference implementation of the same quantization
     (numerically equivalent to the kernel). Separately, the TPU kernel is
     checked against that reference within bf16 rounding.
  3. a lossy change that passes ships behind a config flag, and the
     benchmark reports both variants.
- **Speed:** each step's p50/p99 delta on the target TPU, measured with the §6
  harness against the previous step. A change that doesn't improve p50 or p99
  by more than run-to-run noise gets reverted or explained.

**Roadmap (ordered by expected value ÷ effort and risk):**

| Step | What | Fixes | Type | Expected effect |
|---|---|---|---|---|
| E0 ✅ | **Parity engine:** checkpoint loader (orbax → engine param tree), lean π0.5 forward in plain JAX, same math as openpi. Benchmark harness in `engine/bench`. | — | lossless | ≈ baseline latency; this is the foundation |
| E1 | **Overhead pass:** remove the per-layer weight slicing (B8), fixed-trip 10-step loop (try unrolled), inputs pre-placed on device, donate buffers, persistent compilation cache, review the trace for gaps | B5, B7, B8 | lossless | ~~up to ~11.6 ms~~ **at most ~1.3 ms on device** (E0 trace, 2026-12-07: JAX 0.12.1 already removed B8's slicing, 11.6 → 1.25 ms, and the program has no idle gaps); ~1.1 ms of host time outside it |
| E2 ✅ | **Skip blank cameras:** active-camera count is a static config value; blank slots skip SigLIP and drop out of the prefix. Also E1's batched SigLIP and persistent compilation cache | B1 | lossless (masked tokens never got attention) | ~25% fewer prefix FLOPs. **Measured 2026-12-08: 43.2 → 34.2 ms p50 on v5e (−21%), both configs, parity pass** |
| E3 ✅ | **Prompt length buckets** (e.g. 48/96/200), each compiled ahead of time | B2 | lossless | prefix FLOPs scale with real prompt length. **Measured 2026-12-10, buckets (32, 64, 128, 200): libero 34.2 → 30.5 ms p50 (−11%), droid 34.2 → 31.2 ms (−9%), parity pass; ~22 µs per prompt token** |
| E4 | **W8A16 action expert:** first try XLA-native int8 weights (check whether XLA fuses the dequantize step into the matmul); use the Lab 3 Pallas kernel if it doesn't | B3 | lossy (small) | suffix ~−40% |
| E5 | **W4A16 action expert** (Pallas kernel from Lab 3) | B3 | lossy | suffix ~−65% |
| E6 | **Denoising step count sweep** (10 → 8 → 5 → 3) | B4 | lossy | suffix time scales with step count |
| E7 | **Prefix W8A16 / W8A8** for Gemma 2B + SigLIP; W8A8 uses v5e/v6e int8 MXUs | B6 | lossy (W8A8 riskiest) | W8A16: small; W8A8: up to ~2× prefix compute |
| E8 | **Attention review:** suffix-to-prefix attention with MQA; a Pallas kernel only if the trace shows it matters | — | lossless | likely small. *E9 trace: attention over the KV cache is 1.6% of a denoising step (0.016 ms)* |
| E9 ✅ | **Precomputed adaRMS modulation** (added 2026-12-11 after the denoising step breakdown): the action expert's adaRMS `cond @ kernel` depends only on the timestep, so compute it once per step count and pass the table in; each step stops reading 0.23 GB of kernels | — | lossless | ~−0.36 ms per step. **Measured 2026-12-11: libero 30.5 → 26.8 ms p50 (−12%), droid 31.2 → 27.4 ms (−12%), parity unchanged (identical worst-case numbers to E3)** |

**Target** (reviewed after Phase 1, kept): on a v5e-1 with `pi05_libero`,
device p50 ≤ 30 ms and p99 ≤ 1.15 × p50, using only changes that pass §7.3.
Reasoning: bf16 ideal ≈ 31 ms; with E2 (prefix −25%) and E5 (suffix ≈ −65%)
the ideal drops to ≈ 20 ms, so 30 ms allows ~1.5× overhead above ideal.

Phase 1 check: stock openpi measures 52.7 ms p50 (1.7× its ideal), with p99 only
0.4 ms above p50. **30 ms is below the ideal for today's workload**, so removing
overhead alone (E1) can't reach it. It needs fewer FLOPs and fewer bytes as well:
E2/E3 for the prefix, E4/E5 for the suffix.

*Outcome (2026-12-11):* met without quantization. E2/E3 cut the prefix, and E9 cut the suffix's bytes
losslessly (the adaRMS kernels the Phase 1 estimate missed): 26.8 ms p50 on v5e.

**Phase 3 definition of done:**
- [x] E0–E3 and E9 merged, each passing the lossless rule, with p50/p99 deltas
      recorded.
      E0 done 2026-12-07: lossless on CPU and TPU, device p50 43.2 ms on v5e
      (openpi 52.7 ms; the gap is most likely XLA 0.12.1 vs 0.5.3, see
      [docs/phase3-results.md](../../phase3-results.md)).
      E1 folded into E2 (§8). E2 done 2026-12-08: lossless on CPU and TPU,
      device p50 34.2 ms on v5e for both configs (−21% vs E0).
      E3 done 2026-12-10: lossless on CPU and TPU, device p50 30.5 ms (libero) and
      31.2 ms (droid) on v5e. The ≤ 30 ms libero target is missed by 0.5 ms
      (p99 30.9 ms meets its 1.15 × p50 rule); the denoising steps' memory bandwidth
      is the next target.
      E9 done 2026-12-11: lossless on CPU and TPU, device p50 26.8 ms (libero) and 27.4 ms
      (droid) on v5e. **The ≤ 30 ms libero target is met** (p99 27.05 ms = 1.01 × p50).
- [ ] E4 and E5 evaluated with the full lossy procedure; result and decision
      (default on/off) written down.
- [ ] E6–E8 evaluated or explicitly deferred with a reason.
- [ ] `docs/phase3-results.md`: a table of each step's latency vs. baseline vs.
      ideal, on every TPU generation available (Colab v5e, TRC hardware).
- [ ] One command reproduces the benchmark from a clean checkout.

## 8. Decided by the user

- **Claude writes the code; the user studies it.** Every step ships with an
  explanation of what the code does and why (linked to primer sections), and
  the user runs the benchmarks and reads the traces. Plans should include a
  short "what to look at / what you should understand" note per task, and the
  Pallas lab kernels should be heavily commented for study.

- **Lab 3 (quantized matmul) deferred** (2026-12-06): the memory bottleneck is attacked first,
  without changing numerics. E4/E5 and Lab 3 return as their own plan later.

- **Where checks run** (2026-12-07, after the RTX 3080's VRAM was found faulty): correctness and
  compile checks run locally on the CPU only (interpret mode + cross-lowering for TPU); real-TPU
  correctness and all timing run on Colab; the 3080 isn't used until it's repaired.

- **No feature loss; memory-traffic optimizations first** (2026-12-07): every step keeps what the
  engine can do. A real robot will stream 3 cameras. E2 stays in because it only skips slots the
  config marks as absent: with 3 live cameras it skips nothing, and all 3 are processed. E1, E2, E3,
  the memory bandwidth of the denoising step, and E8 are in scope. Quantization stays deferred (above).

- **E1 folded into E2** (2026-12-07): the E0 TPU trace showed JAX 0.12.1 already removed B8's weight
  slicing (11.6 → 1.25 ms) and the program has no idle gaps, so per-layer weights and the fixed-trip loop
  are dropped. E1's cheap lossless items (one batched SigLIP call for all live slots, the persistent
  compilation cache) move into E2. The E1 plan is superseded.

## 8b. Calls made by the builder (user can override)

- Separate engine package (approach 2), with openpi isolated in its own
  environment and used only through golden fixtures.
- `pi05_libero` is the primary benchmark config, because the LIBERO simulator
  gives a task-level accuracy check on the desktop. `pi05_droid` is the second
  shape.
- Phase 2 and Phase 3 use current JAX, not openpi's 0.5.3 pin.
- Parity tolerance = the measured GPU-vs-TPU disagreement of openpi itself.
  Measured in Phase 1: `pi05_libero` worst max_abs 0.0079, rel_l2 0.0069 (3080
  run-to-run: 0.0049 / 0.0033). `pi05_droid` on LIBERO frames is far more
  sensitive (3080 run-to-run worst max_abs 0.259), so tight parity checks use
  `pi05_libero`, and `pi05_droid` gets a tolerance near its run-to-run floor.
  **Caveat (2026-12-07):** that 3080 has faulty VRAM (confirmed by `memtest_vulkan`), so the 3080-side
  numbers may be inflated. Re-measure on a healthy device (TPU run-to-run, or another GPU) before Phase 3
  relies on them.
- Task-level gate = LIBERO success within 2 percentage points.
- Latency target of 30 ms p50 on a v5e-1 (reviewed after Phase 1 and kept; see §7 Phase 3).
- Specs, plans and results are versioned in git (done in Phase 1; GitHub remote,
  work merged through pull requests).
- Fixtures for `pi05_droid` reuse LIBERO frames, rearranged into DROID's
  camera layout. Parity checks test the math, not the task, so any real images
  work. No DROID dataset download needed.
- The engine supports both `pi05_libero` and `pi05_droid` from E0. They differ
  only in action horizon and normalization stats.
- The LIBERO simulator runs in its own environment, following openpi's
  `examples/libero` setup. It talks to whichever policy (openpi or engine) is
  being evaluated.
- If no Colab TPU is available, Phase 1's TPU steps wait. The 3080 steps,
  Phase 2's local work and E0 continue, and TPU numbers are filled in when
  hardware shows up.

## 9. Left to the builder

- Exact orbax → engine parameter mapping, and whether to reuse openpi's
  tokenizer files directly or via saved fixtures.
- Fixture count and how LIBERO frames are captured.
- Bucket boundaries for prompt lengths (pick from measured prompt lengths).
- LIBERO episode counts per suite, based on observed run-to-run variance.
- Kernel tile sizes (decided by the Lab sweeps and the E-step benchmarks).
- Whether to add a websocket server compatible with openpi's client (likely
  after Phase 3; out of scope here).
