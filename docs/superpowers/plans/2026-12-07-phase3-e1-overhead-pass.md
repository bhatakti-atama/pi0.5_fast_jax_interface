# Phase 3 / E1 — Overhead Pass Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** superseded, never started (2026-12-07). The E0 TPU trace showed JAX 0.12.1 already removed B8's slicing (see [phase3-results.md](../../phase3-results.md), "E0 trace"); E1's batched SigLIP and compilation cache move into E2 (spec §8). Kept for reference. Scope was roadmap step **E1** only.

**Goal:** Remove E0's wasted memory traffic and loop overhead without changing the math: per-layer weights instead of slicing stacked arrays (B8), a fixed-trip denoising loop (B5), one batched SigLIP call instead of three, and a persistent compilation cache. Measure each change on its own against E0 in the same Colab session, then ship the faster combination as E1.

**Architecture:** One new dataclass, `EngineOptions`, names each change, so every variant (E0, each single change, all of them) runs from the same code. The weight layout (stacked vs per-layer) is decided when weights are placed on the device; the model functions pick `lax.scan` or a Python loop from that layout. A new one-process **sweep** (`engine/bench/sweep.py`) reads the checkpoint into host memory once, then for each variant places the weights, runs parity on all 32 TPU fixtures, and times the device view. E0 runs first and again last, so the session measures its own run-to-run spread. A profiler trace of E0 and E1 answers the open question from E0: does XLA 0.12.1 still spend ~22% of device time on `dynamic-slice`?

**Tech Stack:** Python 3.12, uv, JAX 0.12.1 (CPU locally, `jax[tpu]` on Colab), orbax-checkpoint, pytest.

**Spec:** [docs/superpowers/specs/2026-12-04-pi05-tpu-inference-engine-design.md](../specs/2026-12-04-pi05-tpu-inference-engine-design.md): §7 roadmap row E1, §7.3 verification rules, §6 benchmark protocol, §8 "No feature loss; memory-traffic optimizations first". E0's results and lessons: [docs/phase3-results.md](../../phase3-results.md). Project skills: `benchmark`, `colab-tpu` (Task 6), `study-notes` (every task).

**Working style (spec §8):** Claude writes the code; the user studies it. Every task ends with a **Study** note, and the new code says *why* in its comments (what memory traffic it removes).

## Spec items and how E1 handles them

| Spec E1 item | In this plan |
|---|---|
| Remove the per-layer weight slicing (B8) | Task 1: per-layer weight layout plus an unrolled layer loop |
| Fixed-trip 10-step loop (try unrolled) | Task 2: `fori_loop` and fully unrolled, both measured |
| Inputs pre-placed on device | Already true in E0's device view (`Pi05Engine.device_call`). Nothing to do |
| Donate buffers | **Not done, on purpose.** The only per-call inputs are ~2 MB of images and a 1 KB noise array, and XLA already reuses buffers inside one compiled program (the KV cache never leaves it). Donating inputs would break the benchmark's reuse of the same inputs across 200 calls (benchmark rule 4) for no measurable gain |
| Persistent compilation cache | Task 4: opt-in cache directory; measured as first-call time in a second process |
| Review the trace for gaps | Task 5 (trace tool) + Task 7 (read E0 vs E1 traces) |
| *(added)* One SigLIP call for all 3 camera slots | Task 3. E0 reads SigLIP's ~0.8 GB of weights 3 times per inference; batching reads them once. Lossless, and all 3 slots are still processed (spec §8) |

## Global Constraints

- Everything in the [E0 plan's Global Constraints](2026-12-07-phase3-e0-parity-engine.md#global-constraints) still holds: never import openpi; JAX 0.12.1 engine env; CPU-only local runs; dtypes exactly as openpi's; parity rule and floors unchanged; **never loosen a tolerance without asking the user**.
- **Lossless only (spec §7.3).** Every variant must pass action parity against openpi's fixtures from the same device type, within the CPU-vs-TPU floor. No change to the numerics: same dtypes, same op order inside each layer, same time accumulation (`time + dt` in float32, starting at 1.0).
- **No feature loss (spec §8).** All 3 camera slots are always encoded. `image_masks` handling is unchanged.
- **E0 stays runnable.** `EngineOptions` variant `"e0"` must produce E0's exact program: stacked weights + `lax.scan`, `while_loop` with the float condition, 3 separate SigLIP calls. The E0 checkpoint tests keep passing unchanged.
- **Comparisons follow benchmark rule 7:** each single change is measured against E0 in the same session, on the same TPU, with the same JAX and flags. A difference smaller than the session's E0-vs-E0-repeat spread is noise.
- Result files: `results/phase3/<device-slug>-<config>-<label>.json` via `benchlib` (sweep label `e1-sweep`, benchmark label `e1`, parity labels `e1-cpu` / `e1-tpu`, trace summaries `e0-trace-summary` / `e1-trace-summary`).
- Heavy local runs (anything loading the real checkpoint) run one at a time; wrapping them in `systemd-run --user --scope -p MemoryMax=14G -p MemorySwapMax=4G --quiet` is fine when other work is running.

## Review Focus

1. **`num_steps=1` with every loop kind.** The stage split times 1 step; `fori_loop` and the unrolled loop must take exactly one step, the same as the `while_loop`. Test in Task 2 (`test_loop_kinds_agree[1]`).
2. **A blank camera slot in the batched SigLIP call.** The blank slot's tokens must still be computed and masked out exactly as in E0, not dropped or reordered. Test in Task 3 (`test_batched_siglip_matches_per_slot`, slot 3 masked).
3. **Switching variants in one process** (the sweep does this). A variant must not reuse another variant's compiled function or weight layout. Test in Task 5 (`test_sweep_runs_each_variant_with_its_own_layout`).
4. **A compilation-cache directory that doesn't exist yet** (a fresh Colab VM). Expect it to be created and filled on the first compile. Test in Task 4 (`test_compile_cache_dir_created`).
5. **Per-layer weights with the wrong layer count** (a checkpoint/config mismatch). Expect the shape check in `load_params` to fail before the split, naming the key. Test in Task 1 (`test_unstack_layers_rejects_ragged`).

---

### Task 1: Engine options and the per-layer weight layout (B8)

**Files:**
- Create: `engine/models/pi05/options.py`
- Modify: `engine/models/pi05/weights.py` (`unstack_layers`, `load_params(..., layout)`), `engine/models/pi05/siglip.py` (`encode_image`), `engine/models/pi05/gemma.py` (`prefix_forward`, `suffix_forward`)
- Test: `engine/tests/test_options.py`, `engine/tests/test_layout.py`

**Interfaces:**
- Produces:
  - `options.EngineOptions` (frozen dataclass): `layers: Literal["stacked", "per_layer"] = "per_layer"`, `steps_loop: Literal["while", "fori", "unrolled"] = "fori"`, `siglip_batched: bool = True`.
  - `options.VARIANTS: dict[str, EngineOptions]` with exactly these keys, in this order: `"e0"` (stacked, while, False), `"per_layer"` (per_layer, while, False), `"steps_fori"` (stacked, fori, False), `"steps_unrolled"` (stacked, unrolled, False), `"siglip_batched"` (stacked, while, True), `"e1"` (per_layer, fori, True), `"e1_unrolled"` (per_layer, unrolled, True).
  - `options.get_options(name: str) -> EngineOptions` (KeyError listing the valid names).
  - `weights.unstack_layers(params: Params) -> Params`: every `"layers"` dict of stacked arrays (under `siglip`, `llm`, `expert`) becomes a **list** of per-layer dicts. Works on numpy and jax arrays. Raises `ValueError` naming the key if the arrays in one `"layers"` dict don't share the same leading size.
  - `weights.load_params(ckpt_params_dir, cfg, dtype=jnp.bfloat16, layout: str = "stacked") -> Params`: the split happens on the host (numpy views), before `device_put`, so each layer is its own device buffer.
  - `weights.load_host_params(ckpt_params_dir, cfg, dtype=jnp.bfloat16) -> Params` (numpy, stacked, shape-checked) and `weights.place(params_host: Params, layout: str) -> Params` (split if `"per_layer"`, then `device_put`). `load_params` = `place(load_host_params(...), layout)`.
  - `siglip.encode_image`, `gemma.prefix_forward`, `gemma.suffix_forward`: if `p["layers"]` is a list, run a Python `for` loop over it (unrolled in the compiled program); if it's a dict, keep E0's `lax.scan`. Same layer function in both branches. For `suffix_forward`, the per-layer branch indexes the KV cache with a static Python int (`kv_cache[0][i]`).

- [ ] **Step 1: Write the failing tests**

```python
# engine/tests/test_options.py
def test_variants_names_and_e0():
    assert list(VARIANTS) == ["e0", "per_layer", "steps_fori", "steps_unrolled", "siglip_batched", "e1", "e1_unrolled"]
    assert VARIANTS["e0"] == EngineOptions(layers="stacked", steps_loop="while", siglip_batched=False)
    assert VARIANTS["e1"] == EngineOptions()  # the defaults are E1

def test_get_options_unknown_name():
    with pytest.raises(KeyError, match="e0"):
        get_options("nope")

# engine/tests/test_layout.py  (tiny config, random_params, CPU)
def test_unstack_layers_structure():
    p = unstack_layers(random_params(cfg, key))
    assert isinstance(p["llm"]["layers"], list) and len(p["llm"]["layers"]) == cfg.llm.depth
    assert len(p["siglip"]["layers"]) == cfg.siglip.depth
    assert p["llm"]["layers"][1]["q"].shape == expected_shapes(cfg)["llm/layers/q"][1:]

def test_unstack_layers_rejects_ragged():
    p = random_params(cfg, key); p["llm"]["layers"]["q"] = p["llm"]["layers"]["q"][:1]
    with pytest.raises(ValueError, match="llm"):
        unstack_layers(p)

@pytest.mark.parametrize("fn", ["siglip", "prefix", "sample"])
def test_per_layer_matches_stacked(fn):
    # same inputs through both layouts (tiny config); sample = sample_actions num_steps=3 with E0's loop
    a, b = run(fn, params), run(fn, unstack_layers(params))
    np.testing.assert_allclose(np.asarray(a, np.float32), np.asarray(b, np.float32), atol=1e-2, rtol=0)
```

(`1e-2` absolute on the tiny bf16 model allows a different fusion to round one bf16 step differently; the real gate is the checkpoint parity in Step 5.)

- [ ] **Step 2: Run them; expect ImportError / AttributeError.** `cd engine && uv run pytest tests/test_options.py tests/test_layout.py -q`
- [ ] **Step 3: Implement `options.py`, `unstack_layers`, `load_host_params`, `place`, `load_params(layout=)`, and the list branches** in `siglip.encode_image`, `gemma.prefix_forward`, `gemma.suffix_forward`. Each list branch gets a comment: per-layer buffers mean no `dynamic-slice` of a weight stack inside the loop (B8), at the cost of a longer compile (the layer is compiled once per layer instead of once).
- [ ] **Step 4: Run the fast suite; expect PASS.** `uv run pytest -m "not checkpoint" -q`
- [ ] **Step 5: Add a checkpoint test and run it.** In `engine/tests/test_suffix.py`, parametrize `test_sample_actions_matches_openpi` over `layout in ("stacked", "per_layer")` (the per-layer case reuses the module's stacked params through `unstack_layers`, without a second load). Run: `uv run pytest tests/test_suffix.py -m checkpoint -q`. Expect PASS for both layouts within the floor.
- [ ] **Step 6: Commit.** `feat(engine): EngineOptions and per-layer weight layout (B8)`

**Study:** why a stacked array forces a slice: `lax.scan` hands the loop body "row i" of a `[18, ...]` array, and unless XLA can make that a view, it copies the row out on every iteration, which reads each layer's weights twice. Separate buffers have nothing to slice. Look at the cost: compile time grows with the number of layers in the program (E0 compiled one SigLIP layer; now it compiles 27).

---

### Task 2: Fixed-trip denoising loop (B5)

**Files:**
- Modify: `engine/models/pi05/model.py` (`sample_actions`, `make_sample_fn`)
- Test: `engine/tests/test_steps_loop.py`

**Interfaces:**
- Consumes: `EngineOptions` (Task 1).
- Produces: `model.sample_actions(params, cfg, inp, noise, *, num_steps: int, opts: EngineOptions = VARIANTS["e0"]) -> jax.Array` and `model.make_sample_fn(cfg, num_steps, opts: EngineOptions = VARIANTS["e0"])`. The default stays E0, so the existing tests and callers mean E0. `opts.steps_loop`:
  - `"while"`: E0's `lax.while_loop`, unchanged.
  - `"fori"`: `lax.fori_loop(0, num_steps, ...)` over the same carry `(x_t, time)` and the same step body: a trip count the compiler knows.
  - `"unrolled"`: a Python `for _ in range(num_steps)` over the same step body.
  `opts.layers` isn't read here: the layout comes from the params themselves (Task 1).
  All three keep `time` as a float32 carry updated by `time + dt` from 1.0 (openpi's accumulation), so `velocity` sees bit-identical times.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("num_steps", [1, 3, 10])
def test_loop_kinds_agree(num_steps):
    outs = {k: run_tiny(num_steps, EngineOptions(layers="stacked", steps_loop=k, siglip_batched=False))
            for k in ("while", "fori", "unrolled")}
    np.testing.assert_allclose(outs["fori"], outs["while"], atol=1e-2, rtol=0)
    np.testing.assert_allclose(outs["unrolled"], outs["while"], atol=1e-2, rtol=0)

@pytest.mark.parametrize("kind", ["while", "fori", "unrolled"])
@pytest.mark.parametrize("num_steps", [1, 10])
def test_step_count_is_exact(kind, num_steps, monkeypatch):
    calls = []
    real = model.velocity
    def counting(*a, **k):
        v = real(*a, **k)
        jax.debug.callback(lambda: calls.append(1))  # runs on every executed step, not only while tracing
        return v
    monkeypatch.setattr(model, "velocity", counting)
    jax.block_until_ready(run_tiny(num_steps, EngineOptions(layers="stacked", steps_loop=kind, siglip_batched=False)))
    assert len(calls) == num_steps
```

- [ ] **Step 2: Run; expect FAIL** (`opts` is not a parameter yet).
- [ ] **Step 3: Implement the three loop kinds** in `sample_actions`; thread `opts` through `make_sample_fn`. Comment on what each one lets the compiler see.
- [ ] **Step 4: Run the fast suite; expect PASS.**
- [ ] **Step 5: Commit.** `feat(engine): fixed-trip and unrolled denoising loops (B5)`

**Study:** a `while_loop` with a float condition makes the TPU check a value after every step before it knows whether to go on. A `fori_loop` has a known trip count, and an unrolled loop has no loop at all, which lets XLA schedule across steps but makes the program 10× longer.

---

### Task 3: One SigLIP call for all three camera slots

**Files:**
- Modify: `engine/models/pi05/model.py` (`embed_prefix`, `compute_prefix`)
- Test: `engine/tests/test_siglip_batched.py`

**Interfaces:**
- Consumes: `EngineOptions` (Task 1).
- Produces: `model.embed_prefix(params, cfg, inp, opts=VARIANTS["e0"])` and `model.compute_prefix(params, cfg, inp, opts=VARIANTS["e0"])`; `sample_actions` passes its `opts` down. With `opts.siglip_batched`, reshape `inp.images` `[B, 3, H, W, 3]` → `[B*3, H, W, 3]`, call `siglip.encode_image` once, reshape to `[B, 3*256, 2048]` **in slot order** (base, left wrist, right wrist), and build the mask exactly as E0 (each slot's mask repeated 256 times). Without it: E0's per-slot loop, unchanged.

- [ ] **Step 1: Write the failing tests**

```python
def test_batched_siglip_matches_per_slot():
    # tiny config, image_masks [True, True, False] (slot 3 blank, as in both real configs)
    t0, m0, ar0 = embed_prefix(params, cfg, inp, opts=e0)
    t1, m1, ar1 = embed_prefix(params, cfg, inp, opts=dataclasses.replace(e0, siglip_batched=True))
    assert t1.shape == t0.shape and np.array_equal(m1, m0) and np.array_equal(ar1, ar0)
    np.testing.assert_allclose(np.asarray(t1, np.float32), np.asarray(t0, np.float32), atol=1e-2, rtol=0)

def test_batched_siglip_keeps_slot_order():
    # three different images; each 256-token block must match that slot encoded alone
    t1, _, _ = embed_prefix(params, cfg, inp, opts=batched)
    n = cfg.siglip.num_patches
    for slot in range(3):
        alone = siglip.encode_image(params["siglip"], cfg.siglip, inp.images[:, slot])
        np.testing.assert_allclose(np.asarray(t1[:, slot * n:(slot + 1) * n], np.float32),
                                   np.asarray(alone, np.float32), atol=1e-2, rtol=0)
```

- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Implement**, with a comment: one call reads SigLIP's ~0.8 GB of weights once instead of three times, and gives the matmuls 768 rows instead of 256.
- [ ] **Step 4: Run the fast suite; expect PASS.** Then the SigLIP checkpoint test with batching: add a `batched` parametrization to `tests/test_siglip.py::test_matches_openpi_img_tokens` (reshape to slots, compare each slot as before). `uv run pytest tests/test_siglip.py -m checkpoint -q` → PASS.
- [ ] **Step 5: Commit.** `feat(engine): encode all three camera slots in one SigLIP call`

**Study:** batching is a memory-traffic change: at 256 rows SigLIP's matmuls sit near the line between memory-bound and compute-bound (primer §2), so reading the weights once instead of three times matters. Every slot is still encoded.

---

### Task 4: Engine wiring and the persistent compilation cache

**Files:**
- Modify: `engine/models/pi05/engine.py`
- Test: `engine/tests/test_engine.py`

**Interfaces:**
- Consumes: `EngineOptions`, `VARIANTS`, `get_options` (Task 1); `load_params(layout=)`, `place`; `make_sample_fn(cfg, num_steps, opts)` (Task 2).
- Produces:
  - `Pi05Engine(cfg, params, preprocessor, opts: EngineOptions = EngineOptions())`. The constructor checks that the params layout matches `opts.layers` (`ValueError` otherwise). `_fns` is keyed by `num_steps` only, since one engine has one `opts`.
  - `Pi05Engine.load(config_name, opts: EngineOptions = EngineOptions(), compile_cache_dir: Path | None = None)`.
  - `engine.enable_compile_cache(path: Path) -> None`: creates the directory, then sets `jax_compilation_cache_dir`, `jax_persistent_cache_min_compile_time_secs=0`, `jax_persistent_cache_min_entry_size_bytes=0`. Called by `load` when `compile_cache_dir` is given.
  - The engine's default is now E1. `"e0"` is still available everywhere through `get_options("e0")`.

- [ ] **Step 1: Write the failing tests** (tiny engine, extend `tiny_engine(opts=...)`):

```python
@pytest.mark.parametrize("name", list(VARIANTS))
def test_every_variant_matches_e0(name):
    ref = tiny_engine(VARIANTS["e0"]).model_actions(inp, noise, num_steps=3)
    out = tiny_engine(VARIANTS[name]).model_actions(inp, noise, num_steps=3)
    np.testing.assert_allclose(out, ref, atol=1e-2, rtol=0)

def test_layout_mismatch_rejected():
    with pytest.raises(ValueError, match="layers"):
        Pi05Engine(cfg, random_params(cfg, key), StubPreprocessor(cfg), VARIANTS["e1"])  # stacked params, per_layer opts

def test_compile_cache_dir_created(tmp_path):
    d = tmp_path / "new" / "cache"
    enable_compile_cache(d)
    tiny_engine().model_actions(inp, noise, num_steps=1)
    assert d.is_dir() and any(d.iterdir())
```

`test_repeated_calls_identical` and `test_compiles_once_per_num_steps` run for both `"e0"` and `"e1"` (parametrize). Reset `jax_compilation_cache_dir` to `None` after the cache test (fixture with `yield`).

- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Implement.** `tiny_engine(opts)` in the test builds params with `random_params` and, for `per_layer`, `unstack_layers`.
- [ ] **Step 4: Run the fast suite; expect PASS.**
- [ ] **Step 5: Commit.** `feat(engine): engine options (default E1) and persistent compilation cache`

**Study:** the compilation cache saves startup time only (the first call), not per-inference latency. It matters more now, because unrolling made compiling slower.

---

### Task 5: Sweep, options in the existing benchmarks, and the trace tool

**Files:**
- Create: `engine/bench/sweep.py`, `engine/bench/trace_engine.py`
- Modify: `engine/bench/bench_engine.py`, `engine/bench/parity.py` (both get `--options NAME`, default `"e1"`, and `--compile-cache DIR`, default none), `engine/tools/precheck_tpu.py`
- Test: `engine/tests/test_sweep.py`, `engine/tests/test_parity_script.py`, `engine/tests/test_bench_engine.py`, `engine/tests/test_tpu_lowering.py`

**Interfaces:**
- Consumes: `load_host_params`, `place` (Task 1); `Pi05Engine(..., opts)` (Task 4); `bench_engine._device_view`; `metrics.compare_sets`; `benchlib`.
- Produces:
  - `sweep.run(engine_factory, fixtures, tolerance, *, variants: list[str], iters: int) -> dict`: for each name in order, builds the engine through `engine_factory(opts)` (which calls `place` on the shared host params for that variant's layout, reusing the previous device params when the layout is unchanged and deleting them when it changes), runs parity over every fixture (`compare_sets`, `passed` flag), then `_device_view` for `num_steps` 10 and 1, and records `{"options": asdict(opts), "parity": {...}, "num_steps_10": ..., "num_steps_1": ..., "stage_split": ..., "first_call_ms": ...}`. The variant order is `["e0", "per_layer", "steps_fori", "steps_unrolled", "siglip_batched", "e1", "e1_unrolled", "e0_repeat"]`, where `"e0_repeat"` runs `VARIANTS["e0"]` again. Also `results["e0_spread_p50_ms"] = abs(p50(e0) − p50(e0_repeat))` (10 steps).
  - `sweep.main(argv, results_root)`: `--config`, `--fixtures`, `--floor`, `--iters` (default 200), writes `result_path("phase3", device_kind, config, "e1-sweep")`.
  - `trace_engine.main(argv)`: `--config`, `--fixtures`, `--options`, `--out DIR`, `--summary-json PATH`. Warms up 6 calls, traces 5 device-view calls with `jax.profiler.trace(..., create_perfetto_trace=True)`, then runs `trace_summary.summarize` on the newest `*.trace.json.gz` under `DIR` and writes the JSON (same pattern as `reference/trace_openpi.py`).
  - `precheck_tpu.lower_config(name, num_steps, opts_name="e1") -> str`; `main()` lowers both configs × num_steps {1, 10} × every variant in `VARIANTS`.

- [ ] **Step 1: Write the failing tests** (tiny config, stub preprocessor, CPU):

```python
def test_sweep_runs_each_variant_with_its_own_layout(tmp_path):
    seen = []
    def factory(opts):
        seen.append(opts.layers)
        return tiny_engine(opts)
    r = sweep.run(factory, tiny_fixtures(), tolerance={"max_abs": 1.0, "rel_l2": 1.0},
                  variants=sweep.DEFAULT_VARIANTS, iters=3)
    assert list(r["variants"]) == sweep.DEFAULT_VARIANTS
    assert seen == ["stacked", "per_layer", "stacked", "stacked", "stacked", "per_layer", "per_layer", "stacked"]
    assert all(v["parity"]["passed"] for v in r["variants"].values())
    assert r["e0_spread_p50_ms"] >= 0

@pytest.mark.parametrize("name", ["e0", "e1"])
def test_parity_accepts_options(name, tmp_path, monkeypatch):
    # extend the existing monkeypatched Pi05Engine.load in test_parity_script.py to record the opts it receives
    code, path = parity.run([..., "--options", name], results_root=tmp_path)
    assert code == 0 and received_opts == [VARIANTS[name]]

def test_bench_records_options(tmp_path):  # in test_bench_engine.py, tiny engine with opts e1
    r = json.loads(bench_engine.run(tiny_engine(VARIANTS["e1"]), tiny_fixtures(), iters=3, label="t", results_root=tmp_path).read_text())
    assert r["results"]["options"] == asdict(VARIANTS["e1"])

def test_lower_every_variant():  # in test_tpu_lowering.py
    for name in VARIANTS:
        assert "stablehlo" in lower_config("pi05_libero", 1, name)
```

`tiny_fixtures()`: 2 `Fixture` objects whose `model_actions` come from the tiny E0 engine, so every variant passes against them.

- [ ] **Step 2: Run; expect FAIL.**
- [ ] **Step 3: Implement** `sweep.py`, `trace_engine.py`, the `--options` / `--compile-cache` flags, and the precheck loop. `bench_engine` records `"options": asdict(opts)` in its results.
- [ ] **Step 4: Run the fast suite, then `uv run python -m tools.precheck_tpu`; expect PASS and an `OK` line per config × num_steps × variant.**
- [ ] **Step 5: Run local CPU parity for E1 on both configs, one at a time:**
  `uv run python -m bench.parity --config pi05_libero --fixtures ../results/fixtures/pi05_libero/cpu --floor ../results/phase1/noise-floor-pi05_libero-cpu-vs-tpu.json --label e1-cpu --options e1`, then the same for `pi05_droid`. Expect `PASS` for both. A failure is a bug: find it with the stage checks (Tasks 1 and 3 tests), never by loosening the floor.
- [ ] **Step 6: Commit** code plus `results/phase3/cpu-*-parity-e1-cpu.json`. `feat(engine): variant sweep, trace tool, options in parity and benchmark`

**Study:** why one process for the sweep: the checkpoint is read once (droid took 338 s to load on Colab), every variant sees the same device state, and E0 running first and last measures how much the timing drifts within one session. That drift is the noise line every comparison must clear.

---

### Task 6: Colab run script, runbook, tarball, hand-off

**Files:**
- Create: `engine/colab/run_e1_tpu.sh`
- Modify: `docs/colab-tpu-runbook.md` (new section "Phase 3 / E1 — overhead pass")

**Interfaces:**
- Consumes: everything above; `engine/colab/setup_engine_tpu.sh` (unchanged); `reference/colab/pack.sh`.
- Produces: `run_e1_tpu.sh <drive results dir>`, run from the project root with `JAX_PLATFORMS=tpu`, copying `results/phase3/` to Drive after every step (same `save` helper and fixture fetching as `run_engine_tpu.sh`):
  1. TPU tests → `results/phase3/tpu-tests-e1.log`.
  2. **Sweep** on `pi05_libero` (the spec's target config) → `*-pi05_libero-e1-sweep.json`.
  3. For each of `pi05_libero`, `pi05_droid`: parity `--options e1 --label e1-tpu`, then the benchmark `--options e1 --label e1 --compile-cache /content/jax_cache`, then the **same benchmark again** with label `e1-cached` (its `first_call_ms` shows the cache hit).
  4. Traces on `pi05_libero`: `--options e0` and `--options e1` → `results/phase3/traces/{e0,e1}-pi05_libero/` and `results/phase3/tpu-v5-lite-pi05_libero-{e0,e1}-trace-summary.json`.
  Each step is guarded with `|| echo "... FAILED ..."` so one failure doesn't lose the rest of the session.

- [ ] **Step 1: Write the script**; check it with `bash -n engine/colab/run_e1_tpu.sh`. Add `results/phase3/traces/` to `.gitignore` (as Phase 1 does).
- [ ] **Step 2: Write the runbook section:** the same cells as E0 (mount Drive → unpack → `setup_engine_tpu.sh`), then `bash engine/colab/run_e1_tpu.sh /content/drive/MyDrive/pi05_engine/results`, an expected-output line per step, the expected run time, "Disconnected?", and the local command that copies `results/phase3/` home.
- [ ] **Step 3: Commit, then `bash reference/colab/pack.sh`** so the tarball holds this commit.
- [ ] **Step 4: Hand off to the user.** They upload the tarball and run the cells (`colab-tpu` skill). Wait for the results.

**Study:** what to watch in the output: every sweep variant's `parity passed`, then each single change's p50 against `e0`, and `e0_spread_p50_ms` (the noise line).

---

### Task 7: Results, choosing E1's defaults, sign-off

**Files:**
- Modify: `docs/phase3-results.md` (E1 section), `engine/models/pi05/options.py` (only if the sweep says so), the spec (E1 checked off), `README.md` (E1 row), this plan (Status + As-built notes)

- [ ] **Step 1: Check the returned JSON metadata** (TPU v5 lite, JAX 0.12.1, this branch's commit, `LIBTPU_INIT_ARGS`) before using any number.
- [ ] **Step 2: Decide E1's defaults from the sweep.** A single change counts only if it improves the 10-step p50 by more than `e0_spread_p50_ms` and passes parity. If `e1_unrolled` beats `e1` beyond the spread, make `steps_loop="unrolled"` the default; that default then needs `pi05_droid` TPU parity, so note it for the user (a short re-run of step 3 of the script). If a change is slower, drop it from the defaults and say why. Changing the defaults is a Task 7 ruling for the ledger.
- [ ] **Step 3: Read the E0 and E1 trace summaries.** Report `dynamic-slice`'s share of device time in E0 (Phase 1 openpi: 22.5%, 11.6 ms) and whether it's gone in E1. List the top kernel families of E1: they're the input to the next step (memory bandwidth of the denoising step).
- [ ] **Step 4: Write the E1 section of `docs/phase3-results.md`:** sweep table (variant, p50/p99, Δ vs E0, prefix, per step, parity worst max_abs / rel_l2), the E1 row next to openpi and E0 with measured ÷ ideal, first-call time with and without the cache, the trace findings, and "what E1 tells the next step".
- [ ] **Step 5: Update the spec, README and this plan's status and as-built notes; run `cd engine && uv run pytest -m "not checkpoint"`.** Commit.
- [ ] **Step 6:** `superpowers:finishing-a-development-branch`.

**Study:** the sweep table is the lesson: each change is measured alone against the same E0 in the same session, so you can see which one bought what, and which one bought nothing.
