# Phase 3 / E9 — Precomputed adaRMS Modulation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** done (2026-12-11). Measured on v5e: libero 30.5 → 26.8 ms p50, droid 31.2 → 27.4 ms, parity identical to E3's; the ≤ 30 ms target is met. Results: [phase3-results.md § E9](../../phase3-results.md#e9-precomputed-adarms-modulation-2026-12-11). Scope: roadmap step **E9** (new; E4–E8 already name other steps). Lossless.

**Goal:** Stop reading the adaRMS kernels (0.23 GB) on every denoising step. Their output depends only on the timestep, so compute it once per step count and pass the result into the compiled program as a small table. Measure E9 against E3 in one Colab session.

**Architecture:**
- **Model.**
  - `ada_rms_norm` splits into `ada_modulation` (cond → scale/shift/gate source, the expensive matmul) and `ada_rms_apply` (normalize with a given modulation). Both paths share them, so the math is the same code.
  - `time_schedule(num_steps)` replays the loop's float32 time carry.
  - `adarms_table(params, cfg, num_steps)` computes every modulation the loop will need.
  - With the new option `precompute_adarms`, `sample_actions` reads its step's row from the table instead of calling `ada_modulation`.
- **Program signature.** `make_sample_fn` returns `fn(params, inp, noise, adarms=None)`. The table is an argument, not a constant baked into the program, so the program stays weight-independent like today.
- **Engine.**
  - Keeps one table per `num_steps`, built on first use by its own jitted function.
  - `warmup()` builds them, so no request waits on one.
  - `device_call` and `model_actions` pass the table in.
  - The params are unchanged and still shared across options, so E3 still runs from the same engine.
- **Variants.** `e9` = E3 + `precompute_adarms`, and it becomes the default. `e3` stays runnable.

**Tech Stack:** Python 3.12, uv, JAX 0.12.1 (CPU locally, `jax[tpu]` on Colab), pytest.

**Spec:** [docs/superpowers/specs/2026-12-04-pi05-tpu-inference-engine-design.md](../specs/2026-12-04-pi05-tpu-inference-engine-design.md): §7.3 verification rules (lossless: within the Phase 1 noise floor on all fixtures), §6 benchmark protocol, §8 "No feature loss; memory-traffic optimizations first". Evidence and estimate: [docs/phase3-results.md](../../phase3-results.md) § "Denoising step breakdown (2026-12-11)". Previous plan whose code this extends: [2026-12-08-phase3-e3-prompt-buckets.md](2026-12-08-phase3-e3-prompt-buckets.md). Project skills: `benchmark`, `colab-tpu` (Task 4), `study-notes` (every task).

**Working style (spec §8):** Claude writes the code; the user studies it. Every task ends with a **Study** note. New code comments say *why*: what work it removes, and why that's lossless.

## Why this is lossless (read this first)

In every action-expert layer, `ada_rms_norm` computes `modulation = cond.astype(bf16) @ kernel + bias` (gemma.py:59). It then splits that into scale, shift and gate.

- `cond` comes only from the timestep `t`, through `posemb_sincos` and the time MLP (`embed_suffix`, model.py:108–110). The images, the prompt and the noisy actions never reach it.
- `t` follows a fixed float32 carry: `time = 1.0`, then `time = time + dt` with `dt = -1/num_steps`, while `time >= -dt/2`. It is the same for every request.

So for a given `num_steps`, the loop computes the same `num_steps × 37` modulation vectors on every call: 18 layers × 2 norms, plus the final norm.

**Precision trap.** The carry is a float32 running sum, so the values are not exactly 1.0, 0.9, …, 0.1. For 10 steps the third value is `0.79999995`, not `0.8`. The table must replay the same float32 additions; `linspace` or `1 - i/n` would feed slightly different times.

E9 changes where the modulation is computed, not what is computed. It must pass the same parity rule as E3; the tolerance doesn't change.

**No feature loss:** any `num_steps` still works, each with its own table. Inputs, prompts and cameras are untouched.

**Expected effect *(estimate, from the step breakdown)*:**
- **Per step:** −0.358 ms (the `gemma.py:59` rows), from 1.37 to ~1.01 ms.
- **Per inference:** ~−3.6 ms, so libero 30.5 → ~27 ms and droid 31.2 → ~27.6 ms.
- **Device memory:** +2.3 MB per step count (10 × 37 × 3072 bf16).

## As built (2026-12-11)

- The loop's step counter is added only when a table is used, so E3's (and E0's) TPU program is
  byte-identical to before this plan (checked by lowering both at the base commit and after).
- In E9, `suffix_forward` drops the adaRMS kernels from what the layer scan slices, rather than relying on
  XLA to remove unused reads.
- Beyond the plan: `sample_actions` also raises if the table was built for another step count. JAX clamps
  out-of-range indices, so a short table would otherwise reuse its last row without any error.
- The TPU run used commit `f0ecba1` (Task 4 plus that fix). The trace folder held two profiles; the step
  breakdown used the one matching the trace summary (11:38 UTC).
- Measured gain: −0.376 ms per step (estimate −0.358): the norm's own ops also got cheaper (0.024 → 0.008 ms).

## Global Constraints

- Lossless rule (spec §7.3): parity within the Phase 1 noise floor on all 32 fixtures of both configs, on CPU and TPU. **Never change a tolerance or the floor files.**
- E3 stays runnable as variant `e3`, bit-for-bit the same program as before this plan. E2, E0 and the other existing variants also still run.
- dtypes as today: the modulation is bf16 (`x.dtype` of the action expert), `cond` is float32.
- Timing only on the Colab TPU (benchmark skill rule 8). Every result carries the benchmark metadata.
- Comments and docs follow the study-notes skill.

## Review Focus

1. **A `num_steps` where the float32 carry runs a different number of iterations than `num_steps`** → `time_schedule` must give exactly the times the real loop sees, for every n in 1–12, 20 and 50. If the carry ever ran a different count, `time_schedule` raises rather than building a wrong table. *(Task 1 test)*
2. **Batch size 2** (the model takes a batch axis even though the engine sends 1) → E9 matches E3 per batch row; the table broadcasts over the batch. *(Task 2 test)*
3. **An E9 program called without a table** → `ValueError` at trace time naming `precompute_adarms`, never a silent fallback to the per-step matmul. *(Task 2 test)*
4. **The first real request after `warmup()`** → builds no table and compiles nothing, in any bucket, for every warmed step count. *(Task 3 test)*
5. **Switching options on one engine** (`e9` → `e3` → `e9` via `with_options`) → each engine instance has its own tables, and the params are shared and never copied. E3's output is unchanged by E9 having run. *(Task 3 test)*

---

### Task 1: Split adaRMS and replay the time schedule (refactor, no behavior change)

**Files:**
- Modify: `engine/models/pi05/gemma.py` (`ada_rms_norm` → `ada_modulation` + `ada_rms_apply`; `ada_rms_norm` keeps its signature and calls both)
- Modify: `engine/models/pi05/model.py` (extract `time_cond`, `time_schedule`, and the loop's `_continue(time, dt)` predicate)
- Test: `engine/tests/test_e9_model.py`

**Interfaces:**
- Produces:
  - `gemma.ada_modulation(cond: Array[B, W] f32, kernel, bias, dtype) -> Array[B, 3W]` in `dtype`: exactly today's line 59.
  - `gemma.ada_rms_apply(x: Array[B, S, W], modulation: Array[B, 3W]) -> tuple[normed, gate]`: today's lines 60–63.
  - `model.time_cond(params, cfg, t: Array[B] f32) -> Array[B, W] f32`: today's `t_emb` → `cond` lines. `embed_suffix` calls it.
  - `model._continue(time, dt) -> bool array`: today's `cond`. The loop uses it.
  - `model.time_schedule(num_steps: int) -> np.ndarray` float32 `[num_steps]`: replays `np.float32` additions with `dt32 = np.float32(-1.0 / num_steps)` while `time >= -dt32 / 2`. Raises `ValueError` if the count ≠ `num_steps`.

- [ ] **Step 1: Write the failing tests**

```python
def test_time_schedule_ten_steps():
    s = model.time_schedule(10)
    assert s.dtype == np.float32 and s.shape == (10,)
    assert s[0] == np.float32(1.0) and s[1] == np.float32(0.9) and s[2] == np.float32(0.79999995)

@pytest.mark.parametrize("n", [*range(1, 13), 20, 50])
def test_time_schedule_matches_the_real_loop(n):
    # Reference: run jax.lax.while_loop with model._continue and `time + dt` (as sample_actions does),
    # recording each time into a buffer; compare bit for bit (np.testing.assert_array_equal).

def test_ada_split_equals_ada_rms_norm():
    # Random tiny-sized x, cond, kernel, bias: ada_rms_apply(x, ada_modulation(cond, kernel, bias, x.dtype))
    # equals ada_rms_norm(x, cond, kernel, bias) exactly (both outputs).
```

- [ ] **Step 2: Run them to see them fail**

Run: `cd engine && uv run pytest tests/test_e9_model.py -v`
Expected: FAIL (`AttributeError: ... time_schedule` / `ada_modulation`)

- [ ] **Step 3: Implement the split and the helpers.** Move code only; don't change any expression's operands, order or dtype.

- [ ] **Step 4: Run the new tests and the existing model tests**

Run: `cd engine && uv run pytest tests/test_e9_model.py tests/test_suffix.py tests/test_e3_model.py tests/test_engine.py -q`
Expected: all pass (the existing ones unchanged: this is a pure refactor)

- [ ] **Step 5: Commit**

```bash
git add engine/models/pi05/gemma.py engine/models/pi05/model.py engine/tests/test_e9_model.py
git commit -m "refactor(engine): split adaRMS into modulation + apply; replay the denoising time schedule"
```

**Study:** read `ada_rms_norm` before and after, then `time_schedule`. *Check yourself:* why must `time_schedule` add `np.float32` values one by one instead of using `np.linspace(1, 0.1, 10)`?

---

### Task 2: The table, and the model reading it (option `precompute_adarms`, variant `e9`)

**Files:**
- Modify: `engine/models/pi05/options.py`: `precompute_adarms: bool = True` (comment: E9, what it removes, why lossless). `E0` and `VARIANTS["e0" | "skip_absent" | "siglip_batched" | "e2" | "e3"]` set it `False`. New `VARIANTS["e9"] = EngineOptions()`.
- Modify: `engine/models/pi05/model.py`, `engine/models/pi05/gemma.py`
- Test: `engine/tests/test_e9_model.py`

**Interfaces:**
- Consumes: Task 1's `time_schedule`, `time_cond`, `ada_modulation`, `ada_rms_apply`.
- Produces:
  - `model.AdaRMSTable(NamedTuple)`: `layers: Array[num_steps, depth, 2, 3W]` and `final: Array[num_steps, 3W]`, both bf16. Index 0 of the `2` axis is `attn_norm`, index 1 is `mlp_norm`.
  - `model.adarms_table(params, cfg, num_steps) -> AdaRMSTable`: for each time in `time_schedule`, calls `time_cond` on a batch of 1 and `ada_modulation` with the stacked kernels (dtype bf16).
  - `model.make_adarms_table_fn(cfg, num_steps) -> Callable[[params], AdaRMSTable]` (jitted).
  - `gemma.suffix_forward(..., modulation: tuple[Array[depth, 2, 3W], Array[3W]] | None = None)`: when given, the scan feeds each layer its `[2, 3W]` slice, broadcast over the batch, and nothing calls `ada_modulation`.
  - `model.make_sample_fn(cfg, num_steps, opts)` returns `fn(params, inp, noise, adarms: AdaRMSTable | None = None)`. With `opts.precompute_adarms`, `sample_actions` adds a step counter `i` (int32) to the loop carry and passes `(table.layers[i], table.final[i])` to `velocity` / `suffix_forward`. The loop's condition and time update stay `_continue` and `time + dt`. Without the table, it raises `ValueError("... precompute_adarms ...: pass the AdaRMSTable from make_adarms_table_fn")`.
  - Under `e3` and earlier variants, the `adarms` argument is ignored and the program is unchanged.

- [ ] **Step 1: Write the failing tests** (tiny config, CPU; same TOL = 1e-2 rel_l2 as the E2/E3 tests)

```python
def test_table_matches_inline_modulation():
    # For k in range(3), layer l, norm n: table.layers[k, l, n] == ada_modulation(time_cond(t_k), kernel[l, n], bias[l, n])[0];
    # final likewise. assert_allclose(rtol=2**-7, atol=0): within one bf16 rounding step.

@pytest.mark.parametrize("num_steps", [1, 3, 10])
def test_e9_matches_e3(num_steps):           # rel_l2(e9 actions, e3 actions) <= TOL, same inputs/noise

def test_e9_matches_e3_batch_of_two():        # model-level call with batch 2 (two different inputs/noises), per-row rel_l2 <= TOL

def test_e9_never_reads_adarms_kernels():
    # Build the table from the real params, then call the e9 program with every expert adaRMS kernel and bias
    # (layers and final_norm) replaced by NaN: outputs finite and equal (assert_array_equal) to the e9 call on the real params.

def test_e9_without_table_raises():           # pytest.raises(ValueError, match="precompute_adarms")

def test_e3_ignores_table_argument():          # e3 fn with and without a table: assert_array_equal
```

- [ ] **Step 2: Run them to see them fail**

Run: `cd engine && uv run pytest tests/test_e9_model.py -v`
Expected: the new tests FAIL (`KeyError: unknown variant 'e9'` / `AttributeError: adarms_table`); Task 1's still pass

- [ ] **Step 3: Implement the option, `AdaRMSTable`, `adarms_table`, `make_adarms_table_fn`, the `modulation` path in `suffix_forward`, the step counter, and the `make_sample_fn` signature.** Comment at the table: the 0.23 GB / ~0.36 ms per step it removes (results § "Denoising step breakdown") and the float32 carry trap.

- [ ] **Step 4: Run the model tests**

Run: `cd engine && uv run pytest tests/test_e9_model.py tests/test_suffix.py tests/test_e3_model.py tests/test_e2_model.py tests/test_options.py -q`
Expected: all pass

- [ ] **Step 5: Commit**

```bash
git add engine/models/pi05 engine/tests/test_e9_model.py
git commit -m "feat(engine): E9 precomputed adaRMS modulation table; the denoising step reads its row instead of the kernels"
```

**Study:** read `adarms_table`, then the `modulation` branch in `suffix_forward`. *Check yourself:* why is the table an argument of the compiled program rather than a constant inside it? (Hint: what would `with_options` and the compile cache do if it were baked in?) What does the NaN test prove that the parity test can't?

---

### Task 3: Engine, bench defaults and TPU lowering

**Files:**
- Modify: `engine/models/pi05/engine.py`: `_tables: dict[int, AdaRMSTable]`; `_table(num_steps)` (builds once, only when `options.precompute_adarms`, else returns `None`); `device_call` and `model_actions` pass it; the default options become `VARIANTS["e9"]`; `warmup()` docstring mentions tables.
- Modify: `engine/bench/parity.py`, `bench_engine.py`, `trace_engine.py`: the `--variant` default becomes `e9` (benchmark default label `e9`, trace default label `e9-trace-summary`). `engine/bench/sweep.py`: `DEFAULT_VARIANTS = ["e3", "e9", "e3"]`, default label `e9-sweep`.
- Modify: `engine/tools/precheck_tpu.py`: `lower_config` passes an `AdaRMSTable` of `ShapeDtypeStruct`s when the variant precomputes. `main` also lowers `e9` at every bucket with num_steps 10, plus `e9` at 1 step for the 200 bucket: 5 lines per config, 26 `OK` lines in total.
- Test: `engine/tests/test_engine.py`, `test_e3_model.py` (default-variant assertion → `e9`), `test_parity_script.py`, `test_bench_engine.py`, `test_sweep.py`, `test_trace_engine.py` (default updates only), `test_tpu_lowering.py`

**Interfaces:**
- Consumes: Task 2's `make_adarms_table_fn`, `AdaRMSTable`, the `fn(params, inp, noise, adarms)` signature, `VARIANTS["e9"]`.
- Produces: `Pi05Engine._table(num_steps: int) -> AdaRMSTable | None`; the public engine API is unchanged.

- [ ] **Step 1: Write the failing tests**

```python
# test_engine.py
def test_default_options_are_e9():                       # tiny_engine().options == VARIANTS["e9"]
def test_table_built_once_per_num_steps(monkeypatch):    # count make_adarms_table_fn calls over n in (1, 1, 3, 3) → [1, 3]
def test_warmup_leaves_nothing_to_build(monkeypatch):    # after warmup(num_steps=(1, 3)): model_actions in every bucket
                                                         # at 1 and 3 steps adds no sample_actions trace and no table build
def test_switching_options_keeps_e3_unchanged():         # e3 actions before == e3 actions after an e9 call (assert_array_equal),
                                                         # e9.with_options(e3).params is e9.params
# test_tpu_lowering.py
def test_lowers_e9_for_tpu():                            # lower_config("pi05_libero", 10, variant="e9", tokens=32): "while" in text
```

- [ ] **Step 2: Run them to see them fail**

Run: `cd engine && uv run pytest tests/test_engine.py tests/test_tpu_lowering.py -v`
Expected: the new tests FAIL

- [ ] **Step 3: Implement the engine changes, the bench defaults and the precheck.** Update the existing default-variant tests named under Files to `e9`.

- [ ] **Step 4: Run the whole suite and the precheck**

Run: `cd engine && uv run pytest -q -m "not checkpoint" && uv run python -m tools.precheck_tpu`
Expected: all pass, then 26 `OK  pi05_...` lines, including `OK  pi05_libero e9 bucket=32 num_steps=10`

- [ ] **Step 5: Commit**

```bash
git add engine/models/pi05/engine.py engine/bench engine/tools/precheck_tpu.py engine/tests
git commit -m "feat(engine): engine builds one adaRMS table per step count; E9 is the default variant"
```

**Study:** read `Pi05Engine._table` and `warmup`. *Check yourself:* how much device memory do the tables add for a server that warms 1 and 10 steps? (37 × 3072 × 2 B × (1 + 10) ≈ 2.5 MB.)

---

### Task 4: CPU parity, checkpoint tests and the Colab run

**Files:**
- Create: `engine/colab/run_e9_tpu.sh`
- Modify: `docs/colab-tpu-runbook.md` (new section "Phase 3 / E9", same shape as E3's)
- Test: `engine/tests/test_colab_scripts.py`
- Results: `results/phase3/cpu-<config>-parity-e9-cpu.json` for both configs

- [ ] **Step 1: CPU parity for E9, both configs** (heavy; one at a time)

```bash
cd engine
uv run python -m bench.parity --config pi05_libero --variant e9 --fixtures ../results/fixtures/pi05_libero/cpu \
    --floor ../results/phase1/noise-floor-pi05_libero-cpu-vs-tpu.json --label e9-cpu
uv run python -m bench.parity --config pi05_droid --variant e9 --fixtures ../results/fixtures/pi05_droid/cpu \
    --floor ../results/phase1/noise-floor-pi05_droid-cpu-vs-tpu.json --label e9-cpu
```
Expected: `PASS` for both. Worst max_abs / rel_l2 should be close to E3's CPU numbers (libero 48% / 61% of floor, droid 44% / 78%). **If either fails, stop and report to the user with the numbers. Don't touch the tolerance.**

- [ ] **Step 2: Checkpoint tests**

Run: `cd engine && uv run pytest -q -m checkpoint`
Expected: 30 passed (unchanged count; they run E0)

- [ ] **Step 3: Write the script test, see it fail, write `run_e9_tpu.sh`**

```python
def test_e9_script_runs_the_e3_e9_sweep_and_traces_e9():
    # SCRIPT_E9 text: 'rm -rf "$CACHE"' before "--label e9 "; "--variants e3 e9 e3"; "--variant e9 --label e9-tpu";
    # "--variant e9" and "--label e9-trace-summary" in the trace step
```
Run: `cd engine && uv run pytest tests/test_colab_scripts.py -v` → FAIL (no file), then PASS after writing it.

The script is a copy of `run_e3_tpu.sh`, with these changes:
- the TPU test log is `tpu-tests-e9.log`;
- the sweep uses `--label e9-sweep --variants e3 e9 e3`;
- parity, the cold and warm benchmarks and the trace use `--variant e9` with labels `e9-tpu`, `e9`, `e9-warmcache` and `e9-trace-summary`.

- [ ] **Step 4: Write the runbook section.**
  - Cells as for E3, `!bash engine/colab/run_e9_tpu.sh /content/drive/MyDrive/pi05_engine/results`.
  - Expected sweep values: `e3` ~30.5 ms libero / ~31.2 ms droid, and `e9` ~27 / ~27.6 ms *(estimate)*.
  - The trace's `10 steps: wall` should drop about as much.
  - "Bringing results home" lists the `*-e9*` files. The trace folder `results/phase3/traces/*-e9-trace-summary-10step/` is needed for Task 5.

- [ ] **Step 5: Commit, then hand over to the user**

```bash
git add results/phase3/cpu-*-parity-e9-cpu.json engine/colab/run_e9_tpu.sh engine/tests/test_colab_scripts.py docs/colab-tpu-runbook.md
git commit -m "feat(engine): E9 Colab run script and runbook; E9 CPU parity passes for both configs"
```

Then the user packs (`bash reference/colab/pack.sh`), runs the runbook on a v5e-1, and copies the results back. **Task 5 waits for those results.**

**Study:** *Check yourself:* why does the sweep run `e3, e9, e3` in one session instead of comparing with E3's numbers from 12-10?

---

### Task 5: Results write-up (after the Colab run)

**Files:**
- Create (by running locally): `results/phase3/tpu-v5-lite-pi05_libero-e9-step-breakdown.json`
- Modify: `docs/phase3-results.md` (new section `## E9: precomputed adaRMS modulation (<date>)`), the spec §7 roadmap (new row E9, done-definition line), `docs/study-notes.md` (§5.6 E9 and §6.1/§6.2 updated), `docs/primer.md` only if a number there changes
- Modify: this plan's header (`Status: done`, "As built" notes)

- [ ] **Step 1: Check the returned metadata** (colab-tpu skill): device kind `TPU v5 lite`, JAX 0.12.1, the commit from Task 4, the same `LIBTPU_INIT_ARGS` as E3. If the TPU differs, say so and don't compare with E3's 12-10 numbers, only within the sweep.

- [ ] **Step 2: Run the step breakdown on the E9 trace**

```bash
cd engine && uv run python -m bench.step_breakdown \
  --trace ../results/phase3/traces/tpu-v5-lite-pi05_libero-e9-trace-summary-10step/plugins/profile/*/*.trace.json.gz \
  --summary ../results/phase3/tpu-v5-lite-pi05_libero-e9-trace-summary.json \
  --config pi05_libero --prefix-len 544 --label e9-step-breakdown
```
Expected: no `gemma.py:59` row of ~227 MB; `mb_per_step` ≈ 675; `ms_per_step` ≈ 1.0. The budget still counts adaRMS (233 MB), so `budget_ratio` ≈ 0.78. Say so in the write-up rather than changing the tool.

- [ ] **Step 3: Write the E9 section** in E3's shape:
  - **Results table:** device and end-to-end p50/p99, change vs E3, prefix and per-step split, TPU and CPU parity as % of floor, warmup cold/warm, peak device memory.
  - **Sweep table:** with E3's run-to-run spread.
  - **Trace comparison:** E3 vs E9 kernels and bytes per step.
  - **Target:** the ≤ 30 ms libero target, met or not, by the protocol's p50.
  - **Updated ideal table and lessons.**
  - **Every number** comes from the result files.

- [ ] **Step 4: Update the spec roadmap, the study notes and this plan's status**

- [ ] **Step 5: Commit**

```bash
git add results/phase3 docs
git commit -m "results: E9 on TPU v5e (precomputed adaRMS): <E3> -> <E9> ms p50 libero, <droid>, parity <pass/fail>"
```

**Study:** the E9 section, then §6.2's story chart with the E9 line. *Check yourself:* after E9, which group dominates the step, and what is its rate vs the 700 GB/s practical limit?

## Not in this plan

- **Dropping the adaRMS kernels from device memory after the table is built.** E3 and earlier variants still need them, and the engine shares params across options. If you want it, it can be a follow-up that only applies when E9 is the sole variant.
- **Caching tables to disk.** They take milliseconds to build at warmup.
- **Any change to the step count, quantization or attention** (E4–E8).
