# Phase 3 / E3 — Prompt Length Buckets Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** done (2026-12-10). Scope: roadmap step **E3** only. Results: [docs/phase3-results.md](../../phase3-results.md) § E3.

**As built:**
- Implemented as planned. Deviations, all small: the E2 Colab script now names its sweep variants explicitly (the sweep's default changed to `e2 e3 e2`); one more existing engine test was updated for the new E3 default; the sweep keeps `first_call_ms` (no warmup there); `load()`'s docstring tells callers to call `warmup()`.
- Measured on v5e: libero 34.2 → 30.5 ms p50, droid 34.2 → 31.2 ms; parity passes on CPU and TPU for both. The ≤ 30 ms target is missed by 0.5 ms.
- The per-bucket table gives ~22 µs per prompt token; a finer grid would save ≤ 0.2 ms, so the buckets stay (32, 64, 128, 200).
- Deferred minors from the final review: an all-False `token_mask` now raises (the tokenizer always emits BOS); inputs shorter than 200 tokens compile their own shape; the no-recompile tests count traces, not XLA compiles.

**Goal:** Stop running every prompt as 200 tokens. Pad each prompt only up to the smallest of a few fixed lengths ("buckets") that holds it. Compile every bucket when the engine loads, so no request ever waits on a compile. Measure E3 against E2 in one Colab session.

**Architecture:**
- **Config.** `Pi05Config` gains `token_buckets`, default `(32, 64, 128, 200)`. The last bucket is always `max_token_len`.
- **Model.** The model code already works for any prompt length (nothing reads `max_token_len`), and `jax.jit` compiles one program per input shape.
- **Engine.** E3 lives on the host side. The engine counts the prompt's real tokens, picks the bucket, and trims `tokens` / `token_mask` to that length before the call. `Pi05Engine.warmup()` compiles every bucket up front.
- **Switch.** A new `EngineOptions.prompt_buckets` switch keeps E2 runnable.
- **Sweep.** The existing sweep compares `e2`, `e3`, `e2` in one session. A new per-bucket timing table shows how latency grows with bucket size, so the choice of buckets can be checked against data.

**Tech Stack:** Python 3.12, uv, JAX 0.12.1 (CPU locally, `jax[tpu]` on Colab), pytest.

**Spec:** [docs/superpowers/specs/2026-12-04-pi05-tpu-inference-engine-design.md](../specs/2026-12-04-pi05-tpu-inference-engine-design.md): §7 roadmap row E3 ("Prompt length buckets (e.g. 48/96/200), each compiled ahead of time", B2, lossless), §7.3 verification rules, §6 benchmark protocol, §8 "No feature loss". Background: [docs/phase3-results.md](../../phase3-results.md) (E2 results, "What E2 tells E3"). Previous plan, whose code this extends: [2026-12-07-phase3-e2-skip-absent-slots.md](2026-12-07-phase3-e2-skip-absent-slots.md). Project skills: `benchmark`, `colab-tpu` (Task 5), `study-notes` (every task).

**Working style (spec §8):** Claude writes the code; the user studies it. Every task ends with a **Study** note. New code comments say *why*: what work it removes, and why that's lossless.

## Why trimming the padding is lossless (read this first)

The tokenizer pads every prompt to 200 tokens with `token_mask=False` after the real tokens. Those padding tokens behave exactly like E2's absent camera slot:

- They're invalid as attention keys (`make_attn_mask`), so their softmax weight is exactly 0.
- They come *after* every real token and add 0 to `cumsum(input_mask)`. So every real token, and every action token (`positions = sum(prefix_mask) + ...`), keeps its RoPE position.
- The suffix reads the KV cache only through `prefix_mask`, which is False on them.

Cutting them off changes the matmul shapes only, so E3 must pass the same action-parity rule. The tolerance doesn't change.

**No feature loss:** a prompt of any length up to 200 tokens still works, and nothing about it is truncated that E2 wouldn't truncate. Longer prompts are cut to 200 by the tokenizer, as in openpi and E2. Each request is placed in the smallest bucket that holds all of its real tokens. If a trim would drop a real token, the engine raises an error.

**Measured prompt lengths** (the 32 fixtures, real tokens incl. BOS): `pi05_libero` 14–21 (median 14); `pi05_droid` 48–57 (median 49; droid writes the robot state into the prompt).

**Bucket choice (builder's call, spec §9; the user can override):** `(32, 64, 128, 200)`.
- libero lands in 32, so its prefix drops from 712 to 544 tokens (−24%).
- droid lands in 64, so its prefix drops from 712 to 576 (−19%).
- Each extra bucket costs one more compile at startup: about 3.3 s cold, or 0.3 s with the E2 compilation cache. Doubling sizes keep the worst case at under 2× the needed length.
- The per-bucket timing table (Task 4) shows what a finer grid would buy, so the choice can be revisited with data.

**Expected effect (an estimate, not a target):** only the Gemma part of the prefix shrinks; SigLIP doesn't change. Rough estimate: −3 to −4 ms for libero and −3 ms for droid, i.e. ~30–31 ms and ~31 ms device p50 on the v5e. The steps also read a shorter KV cache, a small extra gain. This is the step that should reach or approach the ≤ 30 ms libero target.

## Global Constraints

- Everything in the [E0 plan's Global Constraints](2026-12-07-phase3-e0-parity-engine.md#global-constraints) still holds: never import openpi; JAX 0.12.1 engine env; CPU-only local runs; dtypes exactly as openpi's; parity rule and floors unchanged; **never loosen a tolerance without asking the user**.
- **Lossless only (spec §7.3).** E3 passes action parity against openpi's fixtures from the same device type, within the CPU-vs-TPU floor (`results/phase1/noise-floor-<config>-cpu-vs-tpu.json`), on CPU and TPU.
- **No feature loss (spec §8).** The input format (`ModelInputs` with 200-token `tokens` / `token_mask`) and the tokenizer are unchanged. Bucketing happens inside the engine.
- **E0 and E2 stay runnable.** Variants `"e0"` and `"e2"` have `prompt_buckets=False` and produce their exact previous programs. Model functions keep defaulting to E0 (`opts=E0`).
- **No compile inside a timed loop.** The benchmark and the end-to-end path call `engine.warmup()` before timing, so every bucket is compiled first.
- **Comparisons follow benchmark rule 7:** E3 vs E2 in the same session, E2 first and last. A difference smaller than the E2-vs-E2-repeat spread is noise.
- Result labels: sweep `e3-sweep`; benchmark `e3` / `e3-warmcache`; parity `e3-cpu` / `e3-tpu`; trace `e3-trace-summary`.
- Heavy local runs (anything loading the real checkpoint) run one at a time.
- Report results on the benchmark configs, in general terms.

## Review Focus

1. **A prompt whose real length is exactly a bucket size** (e.g. 32 real tokens). It must land in that bucket, not the next one, and give the same actions as E2. Test in Task 1 (`test_pick_bucket_boundaries`) and Task 2 (`test_e3_matches_e2_across_buckets`).
2. **A request whose bucket wasn't compiled yet** (warmup skipped, or a new bucket). It still works: it compiles on first use, like any jit. But the benchmark must never time that compile. Test in Task 3 (`test_bench_warms_up_every_bucket_before_timing`).
3. **Trimming that would cut a real token** (an inconsistent `token_mask`, e.g. a True after a False, from a caller's own preprocessing). Expect a `ValueError`, not silently dropped text. Test in Task 1 (`test_trim_refuses_to_drop_real_tokens`).
4. **Consecutive requests with different buckets** (droid prompts vary in length with the state). Each must use its own bucket's program and get correct actions, with no recompile after warmup. Test in Task 2 (`test_no_trace_after_warmup_across_buckets`).
5. **A config whose `token_buckets` doesn't end at `max_token_len`, or isn't sorted.** Expect a `ValueError` at config construction: a 200-token prompt must always have a bucket. Test in Task 1 (`test_token_buckets_validated`).

---

### Task 1: Buckets in the config, `pick_bucket`, `trim_to_bucket`

**Files:**
- Create: `engine/models/pi05/buckets.py`
- Modify: `engine/models/pi05/config.py` (`token_buckets` + validation), `engine/models/pi05/options.py` (`prompt_buckets`, variant `"e3"`)
- Test: `engine/tests/test_buckets.py`, `engine/tests/test_options.py`

**Interfaces:**
- Produces:
  - `Pi05Config.token_buckets: tuple[int, ...] = (32, 64, 128, 200)`. `tiny` sets `(4, 8, 12)` (its `max_token_len` is 12). `__post_init__` raises `ValueError` mentioning `token_buckets` unless the tuple is non-empty, strictly increasing, all > 0, and its last value equals `max_token_len`.
  - `EngineOptions.prompt_buckets: bool = True` (the defaults are now E3). `VARIANTS` keys, in order: `"e0"`, `"skip_absent"`, `"siglip_batched"`, `"e2"`, `"e3"`. `e0`, `skip_absent`, `siglip_batched` and `e2` keep their values, with `prompt_buckets=False`; `"e3"` = `EngineOptions()`.
  - `buckets.pick_bucket(n_real: int, buckets: tuple[int, ...]) -> int`: the smallest bucket ≥ `n_real`. `ValueError` if `n_real` exceeds the last bucket, or if `n_real < 1`.
  - `buckets.real_length(token_mask: np.ndarray) -> int`: the index after the last True. Raises `ValueError` if the mask has a False before a True (padding must be at the end).
  - `buckets.trim_to_bucket(mi: ModelInputs, bucket: int) -> ModelInputs`: a copy with `tokens[:bucket]` and `token_mask[:bucket]`; everything else unchanged. Raises `ValueError` if `real_length(mi.token_mask) > bucket`.

- [ ] **Step 1: Write the failing tests**

```python
# engine/tests/test_buckets.py
def test_pick_bucket_boundaries():
    b = (32, 64, 128, 200)
    assert [pick_bucket(n, b) for n in (1, 14, 32, 33, 57, 64, 65, 128, 129, 200)] == [32, 32, 32, 64, 64, 64, 128, 128, 200, 200]
    for bad in (0, 201):
        with pytest.raises(ValueError):
            pick_bucket(bad, b)

def test_real_length_and_gaps():
    assert real_length(np.array([True] * 5 + [False] * 7)) == 5
    with pytest.raises(ValueError, match="padding"):
        real_length(np.array([True, False, True] + [False] * 9))

def test_trim_keeps_real_tokens_and_other_fields():
    # a 12-token ModelInputs with 5 real tokens trimmed to 8: tokens/token_mask length 8, the first 5
    # tokens equal, images/image_masks/state identical objects or equal arrays
    ...

def test_trim_refuses_to_drop_real_tokens():
    # 10 real tokens, bucket 8 → ValueError
    ...

@pytest.mark.parametrize("buckets", [(), (8, 4, 12), (4, 4, 12), (4, 8), (0, 12), (4, 8, 16)])
def test_token_buckets_validated(buckets):
    with pytest.raises(ValueError, match="token_buckets"):
        dataclasses.replace(get_config("tiny"), token_buckets=buckets)

# engine/tests/test_options.py: update test_variants_names_and_values for the new key list and
# prompt_buckets values (e2 == EngineOptions(prompt_buckets=False), e3 == EngineOptions())
```

- [ ] **Step 2: Run them to see them fail**

Run: `cd engine && uv run pytest tests/test_buckets.py tests/test_options.py -v`
Expected: FAIL (`No module named 'models.pi05.buckets'`; the variant list doesn't match).

- [ ] **Step 3: Implement** as in the Interfaces block. `buckets.py` is numpy only, with no JAX: it runs on the host for each request.

- [ ] **Step 4: Run all CPU tests**

Run: `cd engine && uv run pytest -q -m "not checkpoint"`
Expected: all pass. The engine's default is still `VARIANTS["e2"]` (set explicitly in `engine.py`); Task 2 switches it.

- [ ] **Step 5: Commit**

```bash
git add engine/models/pi05/buckets.py engine/models/pi05/config.py engine/models/pi05/options.py engine/tests/test_buckets.py engine/tests/test_options.py
git commit -m "feat(engine): E3 prompt-length buckets in the config, bucket choice and trimming"
```

**Study:** why padding at the end can be cut and padding in the middle couldn't. Why the bucket must be a Python int chosen on the host: JAX compiles one program per input shape, so a few fixed shapes means a few programs, all compilable ahead of time.

---

### Task 2: The engine uses buckets; `warmup()`

**Files:**
- Modify: `engine/models/pi05/engine.py`
- Test: `engine/tests/test_engine.py`, `engine/tests/test_e3_model.py` (new)

**Interfaces:**
- Consumes: Task 1's `pick_bucket`, `real_length`, `trim_to_bucket`, `EngineOptions.prompt_buckets`.
- Produces:
  - `Pi05Engine(..., options=VARIANTS["e3"])` and `Pi05Engine.load(..., options=VARIANTS["e3"])`: the default becomes E3. Update `test_absent_slot_marked_present_raises`, which asserts the default.
  - `Pi05Engine._prepare(inp: ModelInputs, bucket: int | None = None) -> ModelInputs`: runs `_check_inputs`. Then, if `options.prompt_buckets`, trims to `bucket` if one is given, else to `pick_bucket(real_length(inp.token_mask), cfg.token_buckets)`. A forced bucket must be one of `cfg.token_buckets`, else `ValueError`. Without `prompt_buckets` it returns `inp` unchanged, and passing a `bucket` is a `ValueError`. `device_call` and `model_actions` call `_prepare` instead of `_check_inputs`.
  - `Pi05Engine.device_call(inp, noise, num_steps=10, bucket: int | None = None)`: the forced bucket is for the per-bucket timing table.
  - `Pi05Engine.bucket_for(inp: ModelInputs) -> int | None`: the bucket a request would use (`None` without `prompt_buckets`). Used in result metadata.
  - `Pi05Engine.warmup(num_steps: tuple[int, ...] = (10,)) -> float`: compiles the program for every bucket (or the single 200-token shape without `prompt_buckets`) for each step count, using dummy inputs. These are zero images, `image_masks` from `present_slots`, 1 real token, and zero noise. It returns the elapsed ms. The dummy inputs have exactly the shapes and dtypes of real ones, so later calls reuse these programs.

- [ ] **Step 1: Write the failing tests**

```python
# engine/tests/test_e3_model.py  (tiny engine, CPU; StubPreprocessor from test_engine with a configurable real length)
@pytest.mark.parametrize("n_real", [3, 4, 5, 8, 12])   # tiny buckets (4, 8, 12): inside, boundary, next, boundary, last
def test_e3_matches_e2_across_buckets(n_real):
    # same ModelInputs (n_real real tokens), e3 vs e2 model_actions, num_steps=3: rel_l2 <= 1e-2
    # and e3.bucket_for(inp) == pick_bucket(n_real, (4, 8, 12))

def test_forced_bucket_matches_auto_bucket():
    # device_call(..., bucket=12) on a 3-token prompt ≈ device_call(...) (bucket 4): rel_l2 <= 1e-2
    # bucket=8 on a 10-token prompt → ValueError; bucket=5 (not a configured bucket) → ValueError

def test_no_trace_after_warmup_across_buckets(monkeypatch):
    # count sample_actions traces (as test_compiles_once_per_num_steps does); eng.warmup(num_steps=(3,));
    # traces == 3 (one per bucket); then model_actions on prompts of 2, 6, 11, 2 real tokens at num_steps=3:
    # still 3 traces

def test_e2_ignores_buckets():
    # e2 engine: bucket_for(inp) is None; device_call(..., bucket=4) → ValueError; warmup traces once
```

- [ ] **Step 2: Run them to see them fail**

Run: `cd engine && uv run pytest tests/test_e3_model.py tests/test_engine.py -v`
Expected: FAIL (`bucket_for` / `warmup` missing).

- [ ] **Step 3: Implement** as in the Interfaces block. `_fns` stays keyed by `num_steps`: one `jax.jit` function holds a compiled program per input shape.

- [ ] **Step 4: Verify**

Run: `cd engine && uv run pytest -q -m "not checkpoint"`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add engine/models/pi05/engine.py engine/tests/test_e3_model.py engine/tests/test_engine.py
git commit -m "feat(engine): run each prompt in its length bucket; warmup compiles every bucket"
```

**Study:** what `jax.jit` caches (one program per input shape and dtype), and why warmup with dummy inputs gives the real programs. Why the bucket is chosen per request on the host: it costs microseconds, and the device never sees a padded token past the bucket.

---

### Task 3: Bench tools: warmup, bucket metadata, per-bucket timing, sweep, precheck

**Files:**
- Modify: `engine/bench/bench_engine.py`, `engine/bench/sweep.py`, `engine/bench/parity.py` (metadata only), `engine/tools/precheck_tpu.py`
- Test: `engine/tests/test_bench_engine.py`, `engine/tests/test_sweep.py`, `engine/tests/test_tpu_lowering.py`

**Interfaces:**
- Consumes: Task 2's `warmup`, `bucket_for`, `device_call(..., bucket=)`.
- Produces:
  - `bench_engine.run`:
    - Calls `engine.warmup(num_steps=(10, 1))` before any timing, recorded as `results["warmup_ms"]`.
    - Records `results["device"]["bucket"]` = `engine.bucket_for(fixture 0's inputs)`.
    - With `prompt_buckets`, adds `results["per_bucket"]`: for each bucket ≥ fixture 0's bucket, `{"bucket": b, "num_steps_10": summarize_ms(...)}`, timed through `device_call(..., bucket=b)` with `iters` calls after 5 warmup calls.
    - Without `prompt_buckets`, `per_bucket` is `None`.
    - `first_call_ms` stays in the file but is now measured after warmup, so it's no longer a compile time. Rename the key to `first_call_after_warmup_ms`. The compile cost lives in `warmup_ms`.
  - `--variant` default becomes `e3` in `bench.parity`, `bench.bench_engine` and `bench.trace_engine` (benchmark default label `e3`, trace default label `e3-trace-summary`). Update `test_parity_default_variant_is_e2` accordingly (rename it to `..._is_e3`).
  - `sweep.DEFAULT_VARIANTS = ["e2", "e3", "e2"]`. `--variants` gets `choices=list(VARIANTS)`, so a typo fails before the checkpoint loads (a deferred E2 review minor). Each sweep entry gains `"bucket"`. The spread key is now general: `"baseline_spread_ms"` = the |p50| difference between the first variant and its `_repeat`.
  - `parity` metadata gains `"buckets_used"`: a sorted list of the distinct buckets the fixtures used (`None` without `prompt_buckets`).
  - `precheck_tpu`: for each real config, lowers `e0` and `e2` at the 200-token shape (num_steps 1 and 10, as now), and `e3` at every bucket with num_steps 10. It prints `OK  <config> e3 bucket=<b> num_steps=10`, for 16 lines in total. `lower_config(name, num_steps, variant="e2", tokens: int | None = None)`.

- [ ] **Step 1: Write the failing tests**

```python
# test_bench_engine.py
def test_bench_warms_up_every_bucket_before_timing(tmp_path, monkeypatch):
    # count traces as in test_compiles_once_per_num_steps; run(tiny e3 engine, iters=2):
    # all traces happen inside warmup (count right after warmup == count at the end), and
    # results has warmup_ms > 0, device.bucket == 4 for a 3-token fixture, per_bucket buckets [4, 8, 12]

def test_bench_e2_has_no_per_bucket(tmp_path):
    # e2 engine: per_bucket is None and device.bucket is None

# test_sweep.py
def test_sweep_default_variants_and_spread_key():
    assert sweep.DEFAULT_VARIANTS == ["e2", "e3", "e2"]
    # run with variants ["e2", "e3", "e2"]: keys ["e2", "e3", "e2_repeat"], "baseline_spread_ms" >= 0,
    # variants["e3"]["bucket"] == 4

def test_sweep_rejects_unknown_variant_before_loading(monkeypatch):
    # Pi05Engine.load patched to raise; main([... "--variants", "e9"]) → SystemExit from argparse, load never called

# test_tpu_lowering.py: add a case lowering pi05_libero under e3 at tokens=32 (the real config, shapes only)
```

Update the existing tests that read `first_call_ms` or `e0_spread_ms` to the new keys.

- [ ] **Step 2: Run them to see them fail**

Run: `cd engine && uv run pytest tests/test_bench_engine.py tests/test_sweep.py tests/test_tpu_lowering.py -v`
Expected: FAIL on the new tests.

- [ ] **Step 3: Implement** as in the Interfaces block.

- [ ] **Step 4: Verify**

Run: `cd engine && uv run pytest -q -m "not checkpoint" && uv run python -m tools.precheck_tpu`
Expected: all tests pass, then 16 `OK` lines.

- [ ] **Step 5: Commit**

```bash
git add engine/bench engine/tools/precheck_tpu.py engine/tests
git commit -m "feat(engine): benchmark warms up every bucket and times each; sweep compares e2 vs e3"
```

**Study:** why the compile has to stay out of the timed loop, and why the per-bucket table is the evidence for (or against) the bucket sizes.

---

### Task 4: CPU parity on the real checkpoints, Colab script, runbook, hand-off

**Files:**
- Create: `engine/colab/run_e3_tpu.sh`
- Modify: `docs/colab-tpu-runbook.md` (new section "Phase 3 / E3")
- Results: `results/phase3/cpu-<config>-parity-e3-cpu.json` for both configs

- [ ] **Step 1: CPU parity for E3, both configs** (heavy; one at a time)

```bash
cd engine
uv run python -m bench.parity --config pi05_libero --variant e3 --fixtures ../results/fixtures/pi05_libero/cpu \
    --floor ../results/phase1/noise-floor-pi05_libero-cpu-vs-tpu.json --label e3-cpu
uv run python -m bench.parity --config pi05_droid --variant e3 --fixtures ../results/fixtures/pi05_droid/cpu \
    --floor ../results/phase1/noise-floor-pi05_droid-cpu-vs-tpu.json --label e3-cpu
```
Expected: `PASS` for both, and `buckets_used` `[32]` (libero) and `[64]` (droid) in the result metadata. **If either fails, stop and report to the user with the numbers. Don't touch the tolerance.**

- [ ] **Step 2: Checkpoint tests**

Run: `cd engine && uv run pytest -q -m checkpoint`
Expected: 30 passed (they run E0 by default).

- [ ] **Step 3: Write `engine/colab/run_e3_tpu.sh <drive results dir> [config ...]`**

It's a copy of `run_e2_tpu.sh` with these changes:
- the sweep label is `e3-sweep` (default variants `e2 e3 e2`);
- parity uses `--variant e3 --label e3-tpu`;
- the benchmarks use `--variant e3 --label e3` and `--label e3-warmcache`, with the same cache directory, cleared once at the start;
- the trace uses `--variant e3 --label e3-trace-summary`;
- the TPU-test log is `tpu-tests-e3.log`.

Also fix two deferred E2 review minors in the new script only:
- the sweep failure message is neutral ("SWEEP FAILED OR A VARIANT FAILED PARITY");
- `fixtures_for` runs `rm -rf "$fx"` before copying from Drive, so an interrupted copy can't nest.

- [ ] **Step 4: Runbook section "Phase 3 / E3"**

It follows the E2 section's shape. Expected output:
- sweep: `e2`, `e3`, `e2_repeat` all `PASS`; `e2` ~34.2 ms; `e3` roughly 30–31 ms (libero) and ~31 ms (droid); spread < 0.1 ms;
- the benchmark prints the bucket it used (32 libero, 64 droid) and the per-bucket p50s;
- the warm-cache run's `warmup_ms` is far below the cold run's.

Plan for ~50–65 min.

- [ ] **Step 5: Verify, commit, pack**

Run: `bash -n engine/colab/run_e3_tpu.sh && (cd engine && uv run pytest -q -m "not checkpoint" && uv run python -m tools.precheck_tpu)`
Expected: no syntax error, all pass, 16 `OK` lines.

```bash
git add engine/colab/run_e3_tpu.sh docs/colab-tpu-runbook.md results/phase3/cpu-*-parity-e3-cpu.json
git commit -m "feat(engine): E3 Colab run script and runbook; E3 CPU parity passes for both configs"
bash reference/colab/pack.sh
```
Then the user uploads the tarball and runs the cells.

**Study:** what each Colab step answers, and what the per-bucket table will show: how much each padded token costs.

---

### Task 5: Results, defaults, sign-off

**Files:**
- Modify: `docs/phase3-results.md` (E3 section), `README.md`, spec §7 (row E3 ✅, definition of done: E0–E3 complete), this plan (status + as-built notes)
- Results: everything `run_e3_tpu.sh` wrote, copied into `results/phase3/`

- [ ] **Step 1: Check the returned metadata:** `TPU v5 lite`, JAX 0.12.1, the packed commit, E0's `LIBTPU_INIT_ARGS`.
- [ ] **Step 2: Decide the default.** `e3` stays the default if it passes TPU parity on both configs and beats `e2` by more than the spread. If it fails parity, set the default back to `e2` and stop for the user. If the per-bucket table shows a much finer grid would pay (e.g. > 1 ms between neighbouring buckets for the configs' real lengths), propose new buckets to the user; don't change them silently.
- [ ] **Step 3: Write the E3 section** in E2's format:
  - results table vs E2;
  - the sweep;
  - a per-bucket latency table: ms per bucket, and ms per extra padded token;
  - warmup cold vs warm;
  - the trace vs E2;
  - whether the ≤ 30 ms libero target is met (spec §7: p50 ≤ 30 ms and p99 ≤ 1.15 × p50);
  - "What E3 tells the next step" (the denoising steps' memory bandwidth);
  - lessons.
- [ ] **Step 4: Update README and spec**, then commit:

```bash
git add docs README.md results/phase3
git commit -m "results: E3 on TPU v5e (prompt length buckets)"
```

**Study:** read the per-bucket table together: what one prompt token costs on this TPU, and what that means for long prompts.
