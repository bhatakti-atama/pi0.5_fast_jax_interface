# Phase 3 / E2 — Skip Config-Absent Camera Slots Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** done 2026-12-08. Results: [phase3-results.md](../../phase3-results.md), "E2". Written 2026-12-07. Scope: roadmap step **E2**, plus the two E1 items folded into it (spec §8, "E1 folded into E2").

**Goal:** Stop computing camera slots that the config says are absent, encode all present slots in one SigLIP call, and add an opt-in persistent compilation cache. No feature is removed. Each change is measured on its own against E0 in one Colab session, and the faster combination ships as E2.

**Architecture:** `Pi05Config` gains `present_slots`, the camera slots this config ever fills. The model always receives all 3 slots, so the input format doesn't change. With `skip_absent_slots`, it drops absent slots from the prefix before SigLIP. With `siglip_batched`, it runs the remaining slots through SigLIP as one batch. A frozen `EngineOptions` dataclass names both switches, so E0 and every partial variant run from the same code. Weights don't depend on the options, so a one-process **sweep** loads the checkpoint once and builds an engine per variant around the same weights. It runs parity on all 32 fixtures and times the device view for each variant. E0 runs first and again last, to measure the session's own run-to-run spread.

**Tech Stack:** Python 3.12, uv, JAX 0.12.1 (CPU locally, `jax[tpu]` on Colab), orbax-checkpoint, pytest.

**Spec:** [docs/superpowers/specs/2026-12-04-pi05-tpu-inference-engine-design.md](../specs/2026-12-04-pi05-tpu-inference-engine-design.md): §7 roadmap row E2 (and E1's batched-SigLIP / compilation-cache items), §7.3 verification rules, §6 benchmark protocol, §8 "No feature loss" and "E1 folded into E2". Background: [docs/phase3-results.md](../../phase3-results.md) (E0 results, and the E0 trace that retired B8). Project skills: `benchmark`, `colab-tpu` (Task 5), `study-notes` (every task).

**Working style (spec §8):** Claude writes the code; the user studies it. Every task ends with a **Study** note. New code comments say *why*: which work it removes, and why that's lossless.

## Why skipping is lossless (read this first)

In E0, an absent slot (slot 2, `right_wrist_0_rgb`, for both `pi05_libero` and `pi05_droid`) is a zero image with `image_mask=False`. Its 256 tokens still go through SigLIP and Gemma, but:

- `make_attn_mask` marks them invalid as keys, so their logits become `BIG_NEG` and their softmax weight is exactly 0 in float32. No valid token ever reads them.
- Positions come from `cumsum(input_mask) - 1`, and the absent tokens add 0 to it. Every text token and every action token keeps the same RoPE position when they're removed.
- The suffix reads the KV cache only through `prefix_mask`, which is False on those positions.

Removing them changes only the shapes of the matmuls, and with them the bf16 rounding order. So E2 must pass the same action-parity rule as E0. The tolerance doesn't change.

**No feature loss:** `present_slots` comes from the static config, never from looking at the pixels. A config that fills all 3 slots has `present_slots=(0, 1, 2)`, and the skip removes nothing. A present slot whose `image_mask` is False for one request (a camera dropout) is still encoded and masked, exactly as in E0. If the inputs mark a config-absent slot as present, the engine raises an error rather than dropping that image silently.

**Expected effect (an estimate, not a target):** the prefix shrinks from 968 to 712 tokens (−26%), and SigLIP runs on 2 images instead of 3. E0's prefix is 29.2 ms, so E2 should land around 35–37 ms device p50 on the v5e. The suffix's KV cache is also 26% shorter, a small gain per step. Batched SigLIP alone saves less than 1 ms (the prefix is compute-bound). The compilation cache only changes the first call.

## Global Constraints

- Everything in the [E0 plan's Global Constraints](2026-12-07-phase3-e0-parity-engine.md#global-constraints) still holds: never import openpi; JAX 0.12.1 engine env; CPU-only local runs; dtypes exactly as openpi's; parity rule and floors unchanged; **never loosen a tolerance without asking the user**.
- **Lossless only (spec §7.3).** Every variant passes action parity against openpi's fixtures from the same device type, within the CPU-vs-TPU floor (`results/phase1/noise-floor-<config>-cpu-vs-tpu.json`). No change to dtypes or to the op order inside a layer.
- **No feature loss (spec §8).** The model's input format (`Inputs`, `ModelInputs`: 3 image slots, 3 masks) is unchanged. Only config-absent slots are skipped. Runtime `image_masks` on present slots work as in E0.
- **E0 stays runnable.** Variant `"e0"` produces E0's exact program: all 3 slots, 3 separate SigLIP calls. Model functions default to E0 (`opts=E0`), so the E0 checkpoint stage tests (`test_prefix.py`, `test_suffix.py`) pass unchanged. `engine/colab/run_engine_tpu.sh` keeps reproducing E0 by passing `--variant e0`.
- **Comparisons follow benchmark rule 7:** each change is measured against E0 in the same session, on the same TPU, with the same JAX and flags. A difference smaller than the session's E0-vs-E0-repeat spread is noise.
- Result files go to `results/phase3/<device-slug>-<config>-<label>.json` via `benchlib`. Labels: sweep `e2-sweep`; benchmark `e2` and `e2-warmcache`; parity `e2-cpu` / `e2-tpu`; trace `e2-trace-summary`.
- Heavy local runs (anything loading the real checkpoint) run one at a time.
- Report results on the benchmark configs (`pi05_libero`, `pi05_droid`), in general terms.

## Review Focus

1. **The inputs mark a config-absent slot present** (a caller's own preprocessing, or a future config with 3 cameras run under the wrong config name). Expect a `ValueError` naming the slot, never a silently dropped image. Test in Task 2 (`test_absent_slot_marked_present_raises`).
2. **A present slot masked at runtime** (`image_masks=[False, True, False]`, a camera dropout). It must still be encoded and masked, and give the same actions as E0 within tolerance. Test in Task 1 (`test_e2_matches_e0_with_runtime_masked_slot`).
3. **A config with all 3 slots present.** `skip_absent_slots` must be a no-op: prefix length 968 (full size), the same program as `siglip_batched` alone. Test in Task 1 (`test_skip_is_noop_when_all_slots_present`).
4. **Switching variants in one process** (the sweep does this). An engine must never reuse another variant's compiled function. Test in Task 2 (`test_with_options_shares_params_not_programs`).
5. **A compilation-cache directory that doesn't exist yet** (a fresh Colab VM). Expect it to be created and filled on the first compile. Test in Task 3 (`test_compile_cache_dir_created_and_filled`).

---

### Task 1: Options, `present_slots`, and the E2 prefix

**Files:**
- Create: `engine/models/pi05/options.py`
- Modify: `engine/models/pi05/config.py` (`present_slots`, validation), `engine/models/pi05/model.py` (`embed_prefix`, `compute_prefix`, `sample_actions`, `make_sample_fn` take `opts`), `engine/models/pi05/preprocess.py` (`image_masks` from config)
- Test: `engine/tests/test_options.py`, `engine/tests/test_e2_model.py`

**Interfaces:**
- Produces:
  - `options.EngineOptions` (frozen dataclass): `skip_absent_slots: bool = True`, `siglip_batched: bool = True`. The defaults are E2.
  - `options.E0 = EngineOptions(skip_absent_slots=False, siglip_batched=False)`.
  - `options.VARIANTS: dict[str, EngineOptions]`, with exactly these keys in this order: `"e0"` (F, F), `"skip_absent"` (T, F), `"siglip_batched"` (F, T), `"e2"` (T, T).
  - `options.get_options(name: str) -> EngineOptions`. An unknown name raises `KeyError` listing the valid names.
  - `Pi05Config.present_slots: tuple[int, ...] = (0, 1, 2)`. `pi05_libero`, `pi05_droid` and `tiny` set `(0, 1)`. `__post_init__` raises `ValueError` if the tuple is empty, unsorted, has duplicates, or has a value outside `range(num_slots)`.
  - `Pi05Config.prefix_len_for(opts: EngineOptions) -> int`: `len(present_slots) * num_patches + max_token_len` if `opts.skip_absent_slots`, else the existing `prefix_len`.
  - `model.embed_prefix(params, cfg, inp, opts: EngineOptions = E0)`, `model.compute_prefix(..., opts=E0)`, `model.sample_actions(..., *, num_steps, opts=E0)`, `model.make_sample_fn(cfg, num_steps, opts: EngineOptions = E0)`.
  - `Preprocessor.inputs` sets `image_masks[i] = i in cfg.present_slots`. For both real configs that's still `[True, True, False]`, so `test_preprocess` keeps passing.

- [ ] **Step 1: Write the failing tests**

```python
# engine/tests/test_options.py
def test_variants_names_and_values():
    assert list(VARIANTS) == ["e0", "skip_absent", "siglip_batched", "e2"]
    assert VARIANTS["e0"] == E0 == EngineOptions(skip_absent_slots=False, siglip_batched=False)
    assert VARIANTS["e2"] == EngineOptions()

def test_get_options_unknown_name():
    with pytest.raises(KeyError, match="e0"):
        get_options("nope")

@pytest.mark.parametrize("slots", [(), (1, 0), (0, 0), (0, 3)])
def test_present_slots_validated(slots):
    with pytest.raises(ValueError, match="present_slots"):
        dataclasses.replace(get_config("tiny"), present_slots=slots)

def test_prefix_len_for():
    cfg = get_config("pi05_libero")
    assert cfg.prefix_len_for(E0) == 968 and cfg.prefix_len_for(VARIANTS["e2"]) == 712

# engine/tests/test_e2_model.py  (tiny config, random_params, CPU; _inputs(masks) builds Inputs like test_suffix._tiny_inputs)
# Tolerance: rel_l2 <= 1e-2, the same as test_prefix.TOKENS_TOL. Shapes change, so rounding may too.
@pytest.mark.parametrize("name", ["skip_absent", "siglip_batched", "e2"])
def test_variant_actions_match_e0(name):
    # sample_actions with num_steps=3: the variant vs E0, masks [T, T, F]
    assert rel_l2(variant_actions, e0_actions) <= 1e-2

def test_e2_prefix_drops_only_absent_tokens():
    # embed_prefix under e2 vs e0: e2 tokens == e0 tokens at the positions where slot != 2 (within 1e-2),
    # e2 length == cfg.prefix_len_for(e2), and the input masks match after removing slot 2's span
    ...

def test_e2_kv_cache_matches_e0_on_kept_positions():
    # compute_prefix under e2 vs e0: k and v at the kept positions within 1e-2;
    # prefix_mask.sum() is identical (so text and suffix positions are identical)

def test_batched_siglip_matches_per_slot():
    # embed_prefix with siglip_batched=True vs E0, masks [T, T, F]: same length 3*patches+text,
    # each slot's 256-token span within 1e-2 of E0's, slot order preserved (base, left, right)

def test_e2_matches_e0_with_runtime_masked_slot():
    # masks [F, T, F]: slot 0 is present in the config but masked for this request
    assert rel_l2(e2_actions, e0_actions) <= 1e-2

def test_skip_is_noop_when_all_slots_present():
    cfg = dataclasses.replace(get_config("tiny"), present_slots=(0, 1, 2))
    # embed_prefix under e2 has length cfg.prefix_len (all 3 slots) and equals siglip_batched's output exactly
```

- [ ] **Step 2: Run them to see them fail**

Run: `cd engine && uv run pytest tests/test_options.py tests/test_e2_model.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'models.pi05.options'`.

- [ ] **Step 3: Implement**

`options.py` and the config field are as in the Interfaces block. In `embed_prefix`:
- slots = `cfg.present_slots` if `opts.skip_absent_slots`, else `range(cfg.num_slots)`. These are Python ints, so the selection is static and the compiled program has no absent-slot work.
- If `opts.siglip_batched`: take `images[:, slots]` → `[B, L, H, W, 3]`, reshape to `[B*L, H, W, 3]`, make one `encode_image` call, reshape to `[B, L*patches, D]`. This keeps the slot-major order that per-slot concatenation gives. Otherwise keep E0's per-slot loop over `slots`.
- Masks: `jnp.repeat(inp.image_masks[:, slots], patches, axis=1)` for the image part.

Update the `embed_prefix` docstring: B1 is handled by `skip_absent_slots`, and say why it's lossless (the three bullets above, short). `make_sample_fn` closes over `opts`, so each `opts` gets its own `jax.jit`. Leave the `while_loop` alone (E1's loop variants were dropped).

- [ ] **Step 4: Run all CPU tests**

Run: `cd engine && uv run pytest -q -m "not checkpoint"`
Expected: all pass. Previous count plus the new tests; nothing that passed before fails.

- [ ] **Step 5: Commit**

```bash
git add engine/models/pi05/options.py engine/models/pi05/config.py engine/models/pi05/model.py engine/models/pi05/preprocess.py engine/tests/test_options.py engine/tests/test_e2_model.py
git commit -m "feat(engine): E2 options; skip config-absent camera slots and batch SigLIP over present slots"
```

**Study:** why a masked token can be removed without changing the answer (softmax weight exactly 0; positions from `cumsum`). Why `present_slots` must be static: a Python int picks the slots at trace time, so XLA never sees the absent slot. A data-dependent choice would need a fixed-size program anyway. What batching changes on the MXU (M = 512 rows per matmul instead of 2 × 256).

---

### Task 2: Engine options, the absent-slot guard, and `--variant` everywhere

**Files:**
- Modify: `engine/models/pi05/engine.py`, `engine/bench/parity.py`, `engine/bench/bench_engine.py`, `engine/bench/trace_engine.py`, `engine/tools/precheck_tpu.py`, `engine/colab/run_engine_tpu.sh`
- Test: `engine/tests/test_engine.py`, `engine/tests/test_parity_script.py`, `engine/tests/test_bench_engine.py`

**Interfaces:**
- Consumes: Task 1's `EngineOptions`, `VARIANTS`, `get_options`, `make_sample_fn(cfg, num_steps, opts)`.
- Produces:
  - `Pi05Engine(cfg, params, preprocessor, options: EngineOptions = VARIANTS["e2"])`, with `self.options`.
  - `Pi05Engine.load(config_name, options: EngineOptions = VARIANTS["e2"])`.
  - `Pi05Engine.with_options(options) -> Pi05Engine`: same `params` and `preprocessor` objects, a fresh compiled-function cache.
  - `device_call`, `model_actions` and `infer` call `self._check_inputs(inp)` first. With `skip_absent_slots`, if any `inp.image_masks[i]` is True for `i not in cfg.present_slots`, it raises `ValueError` naming the slot index and the config. Slot names, in order: `base_0_rgb`, `left_wrist_0_rgb`, `right_wrist_0_rgb`.
  - CLI: `--variant {e0,skip_absent,siglip_batched,e2}` (default `e2`) on `bench.parity`, `bench.bench_engine` and `bench.trace_engine`. The chosen variant name goes into each result's metadata as `"variant"`.
  - `bench_engine.device_view(engine, fixture, num_steps, iters) -> tuple[dict, float]`: rename of `_device_view`, now public for the sweep.
  - `precheck_tpu` lowers `e0` and `e2` for both configs and both step counts, printing `OK  <config> <variant> num_steps=<n>` (8 lines).
  - `run_engine_tpu.sh` passes `--variant e0` to both of its commands.

- [ ] **Step 1: Write the failing tests**

```python
# engine/tests/test_engine.py
def test_absent_slot_marked_present_raises():
    eng = tiny_engine()  # options default e2; tiny present_slots=(0, 1)
    inp = eng.preprocessor.inputs({"seed": 0})
    inp = dataclasses.replace(inp, image_masks=np.array([True, True, True]))
    with pytest.raises(ValueError, match="right_wrist_0_rgb"):
        eng.model_actions(inp, np.zeros((4, 32), np.float32))
    # E0 accepts it (it never skips): no error
    eng.with_options(VARIANTS["e0"]).model_actions(inp, np.zeros((4, 32), np.float32))

def test_with_options_shares_params_not_programs():
    e2 = tiny_engine()
    e0 = e2.with_options(VARIANTS["e0"])
    assert e0.params is e2.params and e0.preprocessor is e2.preprocessor
    # run both once; each has its own compiled fn and they differ
    assert e0._fn(3) is not e2._fn(3)
    assert e0.options == VARIANTS["e0"] and e2.options == VARIANTS["e2"]

# engine/tests/test_parity_script.py and test_bench_engine.py: extend the existing fakes so that
# `--variant e0` reaches Pi05Engine.load(options=VARIANTS["e0"]) and metadata["variant"] == "e0".
```

- [ ] **Step 2: Run them to see them fail**

Run: `cd engine && uv run pytest tests/test_engine.py tests/test_parity_script.py tests/test_bench_engine.py -v`
Expected: FAIL (`with_options` missing, `--variant` unrecognized).

- [ ] **Step 3: Implement** as in the Interfaces block. (`ModelInputs` is a plain `@dataclass`, so the test's `dataclasses.replace` works.)

- [ ] **Step 4: Verify**

Run: `cd engine && uv run pytest -q -m "not checkpoint" && uv run python -m tools.precheck_tpu`
Expected: all tests pass, then 8 `OK` lines.

- [ ] **Step 5: Commit**

```bash
git add engine/models/pi05/engine.py engine/bench engine/tools/precheck_tpu.py engine/colab/run_engine_tpu.sh engine/tests
git commit -m "feat(engine): engine options with an absent-slot guard; --variant on parity, benchmark and trace"
```

**Study:** why the guard is on the host side: a Python check on numpy masks costs nothing, while a check inside the compiled program can't raise. Why `with_options` can share weights now that E1's per-layer layout is gone: the options change the program, not the weights.

---

### Task 3: Persistent compilation cache (opt-in)

**Files:**
- Create: `engine/models/pi05/compile_cache.py`
- Modify: `engine/bench/bench_engine.py` (`--compile-cache DIR`)
- Test: `engine/tests/test_compile_cache.py`

**Interfaces:**
- Produces: `compile_cache.enable_compile_cache(path: Path) -> Path`. It creates `path` (with parents) and sets `jax_compilation_cache_dir`, `jax_persistent_cache_min_compile_time_secs=0` and `jax_persistent_cache_min_entry_size_bytes=0`. It returns the resolved path. Call it before the first compile. `bench_engine --compile-cache DIR` calls it and records `compile_cache_dir` (or `None`) in the results.

- [ ] **Step 1: Write the failing test**

```python
# engine/tests/test_compile_cache.py  (runs in a subprocess: jax config is process-global)
def test_compile_cache_dir_created_and_filled(tmp_path):
    d = tmp_path / "does" / "not" / "exist"
    code = f"from models.pi05.compile_cache import enable_compile_cache; enable_compile_cache(__import__('pathlib').Path({str(d)!r})); " \
           "import jax, jax.numpy as jnp; jax.block_until_ready(jax.jit(lambda x: x @ x)(jnp.ones((64, 64))))"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ENGINE_DIR, env=env_with_reference_on_path())
    assert d.is_dir() and any(d.iterdir())
```

- [ ] **Step 2: Run it to see it fail**

Run: `cd engine && uv run pytest tests/test_compile_cache.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement** as in the Interfaces block. Checked on 2026-12-07: JAX 0.12.1's CPU backend writes cache entries with these three settings.

- [ ] **Step 4: Verify**

Run: `cd engine && uv run pytest -q -m "not checkpoint"`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add engine/models/pi05/compile_cache.py engine/bench/bench_engine.py engine/tests/test_compile_cache.py
git commit -m "feat(engine): opt-in persistent compilation cache"
```

**Study:** what the cache stores (the compiled TPU binary, keyed by the program, the device and the JAX version). Why it changes startup and never per-call latency.

---

### Task 4: The variant sweep

**Files:**
- Create: `engine/bench/sweep.py`
- Test: `engine/tests/test_sweep.py`

**Interfaces:**
- Consumes: `Pi05Engine.with_options`, `VARIANTS`, `bench_engine.device_view`, `metrics.compare_sets`, `benchlib` writers.
- Produces: `sweep.run(engine, fixtures, floor: dict, *, variants: list[str], iters: int, label: str, results_root: Path) -> Path` and a `main()` CLI with `--config --fixtures --floor --iters (200) --label (e2-sweep)`. The default variant order is `["e0", "skip_absent", "siglip_batched", "e2", "e0"]`. The second `e0` is stored as `"e0_repeat"`.
  - For each variant: `with_options`, parity over all fixtures (`model_actions` vs `f.model_actions`, `compare_sets`, pass against the floor's worst values), then `device_view` at `num_steps=10` and `num_steps=1`.
  - Result `results` dict: `{"variants": {name: {"passed", "worst_max_abs", "worst_rel_l2", "num_steps_10", "num_steps_1", "stage_split", "first_call_ms"}}, "e0_spread_ms": |p50(e0) - p50(e0_repeat)| at 10 steps, "tolerance": {...}}`.
  - Prints one line per variant: `<name>: parity PASS|FAIL (rel_l2 x / floor y)  device p50/p99 a / b ms  prefix c ms  per step d ms`, then `E0 run-to-run spread: s ms`.
  - It doesn't stop when a variant fails parity: it records the failure and goes on. The exit code is 1 if any variant failed.

- [ ] **Step 1: Write the failing test**

```python
# engine/tests/test_sweep.py  (tiny engine; fixtures carry model_actions from the E0 tiny engine itself)
def test_sweep_runs_each_variant_and_records_spread(tmp_path):
    path = sweep.run(tiny_engine(), fixtures, floor={"max_abs": 1.0, "rel_l2": 1.0},
                     variants=["e0", "e2", "e0"], iters=3, label="t", results_root=tmp_path)
    r = json.loads(path.read_text())["results"]
    assert list(r["variants"]) == ["e0", "e2", "e0_repeat"]
    assert all(v["passed"] for v in r["variants"].values())
    assert r["e0_spread_ms"] >= 0 and path.name == "cpu-tiny-t.json"
```

- [ ] **Step 2: Run it to see it fail**

Run: `cd engine && uv run pytest tests/test_sweep.py -v`
Expected: FAIL (no module `bench.sweep`).

- [ ] **Step 3: Implement** as in the Interfaces block.

- [ ] **Step 4: Verify**

Run: `cd engine && uv run pytest -q -m "not checkpoint"`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add engine/bench/sweep.py engine/tests/test_sweep.py
git commit -m "feat(engine): one-process variant sweep (parity + device timing per variant, E0 first and last)"
```

**Study:** why E0 runs twice: the gap between the two runs is the session's noise, and any variant's gain smaller than it means nothing (benchmark rule 7).

---

### Task 5: CPU parity on the real checkpoints, Colab script, runbook, hand-off

**Files:**
- Create: `engine/colab/run_e2_tpu.sh`
- Modify: `docs/colab-tpu-runbook.md` (new section "Phase 3 / E2")
- Results: `results/phase3/cpu-<config>-parity-e2-cpu.json` for both configs

- [ ] **Step 1: CPU parity for E2, both configs** (heavy; one at a time, minutes each)

```bash
cd engine
uv run python -m bench.parity --config pi05_libero --variant e2 --fixtures ../results/fixtures/pi05_libero/cpu \
    --floor ../results/phase1/noise-floor-pi05_libero-cpu-vs-tpu.json --label e2-cpu
uv run python -m bench.parity --config pi05_droid --variant e2 --fixtures ../results/fixtures/pi05_droid/cpu \
    --floor ../results/phase1/noise-floor-pi05_droid-cpu-vs-tpu.json --label e2-cpu
```
Expected: `PASS` for both. droid used 94% of its rel_l2 floor on the CPU under E0, so it has the least room. **If droid fails, stop and report to the user with the numbers. Don't touch the tolerance** (Global Constraints).

- [ ] **Step 2: Run the checkpoint tests too**

Run: `cd engine && uv run pytest -q -m checkpoint`
Expected: same pass count as before E2. These tests run E0 by default.

- [ ] **Step 3: Write `engine/colab/run_e2_tpu.sh <drive results dir> [config ...]`**

It follows `run_engine_tpu.sh`: fixtures from Drive if missing, `save()` after every step, carry on after a failure. Per config, in order:
1. `bench.sweep` (label `e2-sweep`).
2. `bench.parity --variant e2 --label e2-tpu`.
3. `bench.bench_engine --variant e2 --label e2 --compile-cache /root/.cache/pi05_engine/jax_cache` (cold cache, this config's first E2 compile).
4. `bench.bench_engine --variant e2 --label e2-warmcache --compile-cache /root/.cache/pi05_engine/jax_cache` (second process, warm cache).

After both configs, `bench.trace_engine --config pi05_libero --variant e2 --label e2-trace-summary`. Before the configs, run the TPU tests as `run_engine_tpu.sh` does, with the log going to `results/phase3/tpu-tests-e2.log`.

- [ ] **Step 4: Runbook section "Phase 3 / E2"**

Same shape as the E0 section: before-you-start (CPU tests, `precheck_tpu`, `pack.sh`), cells 1–3 (cell 3 runs `run_e2_tpu.sh`), expected output per step, disconnected, bringing results home, if something fails. Expected numbers:
- sweep: every variant `PASS`; `skip_absent` and `e2` around 35–37 ms; `siglip_batched` within ~1 ms of E0; E0 spread under ~0.1 ms.
- `e2-warmcache` first call: well under E2's cold first call (~2.5 s for E0).

Plan for ~45–60 min, most of it checkpoint downloads.

- [ ] **Step 5: Verify, commit, pack**

Run: `bash -n engine/colab/run_e2_tpu.sh && (cd engine && uv run pytest -q -m "not checkpoint" && uv run python -m tools.precheck_tpu)`
Expected: no syntax error, all tests pass, 8 `OK` lines.

```bash
git add engine/colab/run_e2_tpu.sh docs/colab-tpu-runbook.md results/phase3/cpu-*-parity-e2-cpu.json
git commit -m "feat(engine): E2 Colab run script and runbook; E2 CPU parity passes for both configs"
bash reference/colab/pack.sh
```
Then the user uploads the tarball and runs the cells. Claude waits for the results.

**Study:** what each Colab step answers. Sweep: which change gives the gain, and is it real. Parity: is E2 lossless on the TPU. Benchmark: E2's full protocol numbers. Warm-cache run: what the cache buys at startup. Trace: where E2's time goes now.

---

### Task 6: Results, defaults, sign-off

**Files:**
- Modify: `docs/phase3-results.md` (E2 section), `README.md` (Phase 3 table and status), spec §7 (roadmap row E2 ✅, definition-of-done note), this plan (status + as-built notes)
- Results: everything `run_e2_tpu.sh` wrote, copied back into `results/phase3/`

- [ ] **Step 1: Check the returned metadata** (`colab-tpu` skill): device kind `TPU v5 lite`, JAX 0.12.1, project commit = the packed commit, same `LIBTPU_INIT_ARGS` as E0. If the TPU type differs, say so and don't compare against E0's numbers.
- [ ] **Step 2: Decide the shipped default.** `e2` stays the engine default if it passes TPU parity and beats E0 by more than the E0 spread. If `siglip_batched` alone is within the spread of E0, keep it anyway when it isn't slower: it is lossless and simplifies the prefix. Write down which way it went. If `e2` fails TPU parity, set the default back to `e0` and stop for the user.
- [ ] **Step 3: Write the E2 section of `docs/phase3-results.md`:**
  - per-config tables in E0's format, plus a sweep table (variant, parity share of floor, p50/p99, prefix, per step);
  - the cold vs warm first-call times;
  - the E2 trace's top kernels next to E0's;
  - device ÷ ideal (libero);
  - "What E2 tells E3";
  - lessons. Keep the lessons plain, as in E0's.
- [ ] **Step 4: Update `README.md` and spec §7**, then commit:

```bash
git add docs README.md results/phase3
git commit -m "results: E2 on TPU v5e (skip config-absent slots, batched SigLIP, compile cache)"
```

**Study:** read the sweep table together: which change bought what, and how sure the numbers are.

---

## As-built notes (2026-12-08)

- Built on branch `phase3-e2`, inline (native) execution, with one fresh whole-branch review before the TPU run.
- Additions beyond the plan: `options.name_of` (variant name in result metadata); `sweep --variants`;
  `trace_engine_tpu.sh` passes `--variant e0` so it keeps reproducing the E0 trace.
- Review fixes before the TPU run: `run_e2_tpu.sh` empties the compilation cache first, so a re-run on a
  surviving VM still measures a cold cache; the sweep times each variant before its parity pass, so
  `first_call_ms` is a real compile.
- Deferred review minors: E0's program now picks the image masks with a gather instead of slices
  (bit-identical outputs); the sweep failure message says "parity" for any failure; `--variants` isn't
  validated before the checkpoint loads; a one-config re-run still re-runs the libero trace; an interrupted
  fixture copy could nest into `tpu/tpu`.
- TPU result: `e2` 34.2 ms p50 on both configs, parity pass. `skip_absent` alone failed droid's max_abs
  floor on the TPU (109%) while `e2` passed (46%). Judged as rounding noise (see the results doc); `e2`
  remains the default; tolerance unchanged.
