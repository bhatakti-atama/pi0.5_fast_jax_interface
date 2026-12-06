# Phase 1 — openpi π0.5 Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** complete (2026-12-05). All tasks done, on the RTX 3080 and a Colab TPU v5e-1; 42 tests pass. Results: [docs/phase1-baseline.md](../../phase1-baseline.md). Where execution differed from this plan: [As-built notes](#as-built-notes).

**Goal:** Measure stock openpi π0.5 inference latency (p50/p99, prefix vs. per-step) on the RTX 3080 and a Colab TPU, capture profiler traces, and produce golden fixtures plus a GPU-vs-TPU noise floor for all later correctness checks.

**Architecture:** openpi is cloned at a pinned commit into `third_party/openpi` and used through its own `uv` environment. Our scripts live in `reference/`, a flat folder of small modules run with that environment (`uv run --project third_party/openpi ...`). Pure-numpy helpers (timing stats, result files, fixtures, output comparison) are unit-tested. The model-touching scripts get tests marked `slow` that need the GPU and a downloaded checkpoint.

**Tech Stack:** Python 3.11, uv, openpi @ `215abfb217dbac7d5f1273282331b9b1866c0479`, JAX 0.5.3 (`jax[cuda12]` locally, `jax[tpu]` on Colab), pytest, LeRobot (an openpi dependency) for LIBERO frames, `jax.profiler` + Perfetto/XProf.

**Spec:** [docs/superpowers/specs/2026-12-04-pi05-tpu-inference-engine-design.md](../specs/2026-12-04-pi05-tpu-inference-engine-design.md). Phase 1 is §7, the protocol is §6. Background: [docs/primer.md](../../primer.md).

**Working style (user decision, spec §8):** Claude writes all code; the user studies it. Every task ends with a **"Study"** note: which files to read, which primer sections they connect to, and what the user should be able to explain afterward. Code is commented for a reader new to JAX: explain *why*, not syntax.

## Global Constraints

- openpi pinned to commit `215abfb217dbac7d5f1273282331b9b1866c0479`; JAX `0.5.3` (openpi's pin). Never upgrade JAX inside openpi's env.
- Install with `GIT_LFS_SKIP_SMUDGE=1 uv sync` then `GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .` (git-lfs isn't installed on this machine; the variable makes that fine).
- Every GPU run sets `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
- Benchmark protocol (spec §6): discard 1 compile call + 5 warmup calls; ≥200 timed calls; every call ends with `jax.block_until_ready`; report p50, p90, p99, max, mean in ms; fixed fixture inputs and fixed noise.
- Stage split: per_step = (t10 − t1) / 9; prefix = t1 − per_step, from p50 of `num_steps=1` and `num_steps=10`.
- Configs: `pi05_libero` (primary; action_horizon 10) and `pi05_droid` (action_horizon 15). Model action dim is 32.
- Results go to `results/phase1/<device>-<config>-<label>.json` with metadata: device kind, platform, JAX/jaxlib version, openpi commit, project commit, XLA flags, UTC date, config, label.
- Fixtures: 32 per config, built from real LIBERO frames (DROID fixtures reuse the same frames, remapped). Noise seed = fixture index.
- Profiler traces (`results/phase1/traces/`) and fixture `.npz` directories are git-ignored; JSON results and write-ups are committed.

## Review Focus

1. **Async timing.** A timed function that returns before the device finishes must not produce a low number → `time_calls` must block on the result; test with a fake that records whether it was blocked (Task 2).
2. **Compile time leaking into stats.** Changing `num_steps` or input shapes between calls triggers a recompile → each stage-split variant gets its own warmup; test that warmup calls are excluded from samples (Task 2).
3. **Fixture/noise mismatch.** Comparing outputs produced with different noise or a different fixture order gives meaningless errors → fixtures are compared by id, and mismatched id sets or shapes raise (Task 3).
4. **Prompt survives the save/load round trip.** numpy can silently turn a Python `str` into a 0-d array or object array → round-trip test asserts `isinstance(prompt, str)` and equality (Task 4).
5. **Out-of-memory on the 10 GB card.** Preallocation grabs 75% of VRAM up front → the smoke test asserts `XLA_PYTHON_CLIENT_PREALLOCATE=false` is set before JAX is imported, and records peak memory (Task 5).

---

### Task 1: Project scaffold and openpi environment

**Files:**
- Create: `.gitignore`, `README.md`, `reference/pytest.ini`, `reference/tests/test_env.py`
- Create (by clone): `third_party/openpi/`

**Interfaces:**
- Produces: a working openpi env invoked as `uv run --project third_party/openpi <cmd>`; pytest config with markers `slow` (needs GPU + checkpoint) and `pythonpath = .` so tests import `benchlib`, `metrics`, `fixtures`, `openpi_runner` directly.

- [x] **Step 1: Initialize git and ignore rules**

`git init` at the project root. `.gitignore` covers: `third_party/`, `results/phase1/traces/`, `results/fixtures/`, `__pycache__/`, `.venv/`, `.pytest_cache/`, `*.egg-info/`. README: two paragraphs (what the project is, a link to the spec and primer) plus the env-setup commands from Step 2.

- [x] **Step 2: Clone and install openpi at the pinned commit**

```bash
git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi third_party/openpi
git -C third_party/openpi checkout 215abfb217dbac7d5f1273282331b9b1866c0479
git -C third_party/openpi submodule update --init --recursive
cd third_party/openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e . && cd -
```
Expected: completes without error. If `uv sync` fails on Pop!_OS, record the error in the README's troubleshooting section before working around it.

- [x] **Step 3: Write the environment test**

`reference/pytest.ini`: `[pytest]`, `pythonpath = .`, `markers = slow: needs GPU and a downloaded checkpoint`.

```python
# reference/tests/test_env.py
import os
import jax, openpi

def test_jax_version_is_openpi_pin():
    assert jax.__version__ == "0.5.3"

def test_jax_sees_accelerator():
    # "gpu" locally; the Colab runbook sets EXPECT_PLATFORM=tpu
    assert jax.devices()[0].platform == os.environ.get("EXPECT_PLATFORM", "gpu")

def test_openpi_importable():
    from openpi.training import config
    assert config.get_config("pi05_libero").model.action_horizon == 10
```

- [x] **Step 4: Run it**

Run: `uv run --project third_party/openpi pytest reference/tests/test_env.py -v`
Expected: 3 passed.

- [x] **Step 5: Commit**

```bash
git add .gitignore README.md reference/ docs/
git commit -m "chore: scaffold project, pin openpi, env smoke test"
```

**Study:** README setup section; `third_party/openpi/pyproject.toml` (find the `jax[cuda12]==0.5.3` pin and explain why uv installs CUDA itself, primer §3.1). Be able to say what `uv run --project` does.

---

### Task 2: Benchmark library (`benchlib.py`)

**Files:**
- Create: `reference/benchlib.py`
- Test: `reference/tests/test_benchlib.py`

**Interfaces:**
- Produces:
  - `summarize_ms(samples_ms: Sequence[float]) -> dict[str, float]`: keys `p50, p90, p99, max, mean, n`. Raises `ValueError` on an empty input.
  - `time_calls(fn: Callable[[], Any], *, warmup: int = 6, iters: int = 200, block: Callable[[Any], Any] = jax.block_until_ready) -> list[float]`: calls `fn` `warmup` times untimed, then `iters` times timed with `time.perf_counter`, calling `block(result)` inside the timed region. Returns ms per call.
  - `stage_split(t1_ms: float, t10_ms: float, num_steps: int = 10) -> dict[str, float]`: keys `per_step_ms, prefix_ms`.
  - `device_slug(device_kind: str) -> str`: lowercase, non-alphanumerics → `-`, collapsed and stripped (`"NVIDIA GeForce RTX 3080"` → `"nvidia-geforce-rtx-3080"`).
  - `result_path(phase: str, device_kind: str, config: str, label: str, root: Path = Path("results")) -> Path`
  - `collect_metadata(config: str, label: str) -> dict[str, str]`: keys listed in Global Constraints. Commits come from `git rev-parse HEAD` (project, and `-C third_party/openpi`); `"unknown"` if git fails. `xla_flags` = `os.environ.get("XLA_FLAGS", "")`.
  - `write_result(path: Path, results: dict, metadata: dict) -> Path`: writes `{"metadata": ..., "results": ...}` as indented JSON and creates parent dirs.

- [x] **Step 1: Write failing tests**

```python
def test_summarize_ms_percentiles():
    s = summarize_ms(list(range(1, 101)))  # 1..100
    assert s["n"] == 100 and s["max"] == 100 and s["mean"] == 50.5
    assert s["p50"] == pytest.approx(50.5) and s["p99"] == pytest.approx(99.01)

def test_summarize_ms_empty_raises():
    with pytest.raises(ValueError): summarize_ms([])

def test_time_calls_excludes_warmup_and_blocks_each_call():
    calls, blocked = [], []
    out = time_calls(lambda: calls.append(1) or len(calls), warmup=3, iters=5,
                     block=lambda r: blocked.append(r))
    assert len(calls) == 8 and len(out) == 5
    assert blocked == [4, 5, 6, 7, 8]          # only timed calls, each one blocked

def test_time_calls_measures_blocking_time():
    out = time_calls(lambda: None, warmup=0, iters=3, block=lambda r: time.sleep(0.01))
    assert min(out) >= 10.0

def test_stage_split():
    assert stage_split(30.0, 48.0) == {"per_step_ms": 2.0, "prefix_ms": 28.0}

def test_device_slug():
    assert device_slug("NVIDIA GeForce RTX 3080") == "nvidia-geforce-rtx-3080"
    assert device_slug("TPU v5 lite") == "tpu-v5-lite"

def test_result_path():
    assert result_path("phase1", "TPU v5 lite", "pi05_libero", "device") == \
        Path("results/phase1/tpu-v5-lite-pi05_libero-device.json")

def test_write_result_roundtrip(tmp_path):
    p = write_result(tmp_path / "a/b.json", {"p50": 1.0}, {"config": "x"})
    assert json.loads(p.read_text()) == {"metadata": {"config": "x"}, "results": {"p50": 1.0}}

def test_collect_metadata_keys():
    m = collect_metadata("pi05_libero", "device")
    assert set(m) >= {"device_kind", "platform", "jax_version", "jaxlib_version", "openpi_commit",
                      "project_commit", "xla_flags", "date_utc", "config", "label"}
```

- [x] **Step 2: Run, expect failure**

Run: `uv run --project third_party/openpi pytest reference/tests/test_benchlib.py -v`
Expected: FAIL (`ModuleNotFoundError: benchlib`).

- [x] **Step 3: Implement `reference/benchlib.py`**

Percentiles use `numpy.percentile` with the default linear method (that's what the expected values above assume).

- [x] **Step 4: Run, expect pass**

Same command. Expected: 9 passed.

- [x] **Step 5: Commit** — `git commit -m "feat(reference): benchmark stats, timing and result files"`

**Study:** `time_calls`, and why `block` sits *inside* the timed region (primer §3.1 point 4, §3.5). Why p99 matters for a robot (primer §2.3). Do the `stage_split` arithmetic by hand once.

---

### Task 3: Output comparison (`metrics.py`)

**Files:**
- Create: `reference/metrics.py`
- Test: `reference/tests/test_metrics.py`

**Interfaces:**
- Produces:
  - `compare_actions(a: np.ndarray, b: np.ndarray) -> dict`: `max_abs: float`, `rel_l2: float` (= ‖a−b‖₂ / ‖b‖₂; `b` is the reference), `per_dim_max_abs: list[float]` (max over all axes but the last). Raises `ValueError` on a shape mismatch. Computed in float64.
  - `compare_sets(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict`: keys `worst_max_abs, worst_rel_l2, mean_rel_l2, per_fixture: dict[str, dict]`. Raises `ValueError` if the id sets differ.

- [x] **Step 1: Write failing tests**

```python
def test_identical_is_zero():
    x = np.ones((10, 32), np.float32)
    r = compare_actions(x, x)
    assert r["max_abs"] == 0.0 and r["rel_l2"] == 0.0 and len(r["per_dim_max_abs"]) == 32

def test_known_difference():
    b = np.zeros((2, 3)); b[0, 0] = 2.0
    a = b.copy(); a[1, 2] = 1.0
    r = compare_actions(a, b)
    assert r["max_abs"] == 1.0 and r["rel_l2"] == pytest.approx(0.5)
    assert r["per_dim_max_abs"] == [0.0, 0.0, 1.0]

def test_shape_mismatch_raises():
    with pytest.raises(ValueError): compare_actions(np.zeros((10, 32)), np.zeros((15, 32)))

def test_compare_sets_by_id_not_order():
    a = {"f0": np.zeros((2, 2)), "f1": np.ones((2, 2))}
    b = {"f1": np.ones((2, 2)), "f0": np.zeros((2, 2))}
    assert compare_sets(a, b)["worst_max_abs"] == 0.0

def test_compare_sets_id_mismatch_raises():
    with pytest.raises(ValueError): compare_sets({"f0": np.zeros(1)}, {"f1": np.zeros(1)})
```

- [x] **Step 2: Run, expect failure** — `uv run --project third_party/openpi pytest reference/tests/test_metrics.py -v` → FAIL (module missing).
- [x] **Step 3: Implement `reference/metrics.py`.** A zero-norm reference with a nonzero difference gives `rel_l2 = inf`.
- [x] **Step 4: Run, expect pass** → 5 passed.
- [x] **Step 5: Commit** — `git commit -m "feat(reference): action comparison metrics"`

**Study:** why relative L2 *and* max-abs (one catches broad drift, the other a single bad joint). This is the yardstick for every Phase 3 change (spec §7.3).

---

### Task 4: Fixture format (`fixtures.py`)

**Files:**
- Create: `reference/fixtures.py`
- Test: `reference/tests/test_fixtures.py`

**Interfaces:**
- Produces:
  - `@dataclass Fixture`: `id: str`, `obs: dict[str, np.ndarray | str]` (a raw policy input dict exactly as `policy.infer` takes it, e.g. LIBERO keys `observation/image`, `observation/wrist_image`, `observation/state`, `prompt`), `noise: np.ndarray` (float32, `(action_horizon, 32)`), `model_actions: np.ndarray | None` (float32 `(action_horizon, 32)`, output of `sample_actions` before output transforms), `actions: np.ndarray | None` (after output transforms).
  - `make_noise(seed: int, action_horizon: int, action_dim: int = 32) -> np.ndarray`: `np.random.default_rng(seed).standard_normal((action_horizon, action_dim)).astype(np.float32)`.
  - `save_fixtures(directory: Path, fixtures: list[Fixture], meta: dict) -> None`: writes `meta.json` (which includes the ordered id list) and one `<id>.npz` per fixture. Obs keys are stored with the prefix `obs::`. Strings are stored as `np.array(s)` (unicode dtype) and restored with `str(...)`. `None` arrays are omitted.
  - `load_fixtures(directory: Path) -> tuple[list[Fixture], dict]`: ordered as in `meta.json`.
  - `model_actions_by_id(fixtures: list[Fixture]) -> dict[str, np.ndarray]`: input to `metrics.compare_sets`. Raises `ValueError` if any fixture has `model_actions is None`.

- [x] **Step 1: Write failing tests**

```python
def _fx(i, with_out=True):
    obs = {"observation/image": np.zeros((224, 224, 3), np.uint8),
           "observation/state": np.arange(8, dtype=np.float64), "prompt": "pick up the bowl"}
    out = np.full((10, 32), i, np.float32) if with_out else None
    return Fixture(id=f"f{i:02d}", obs=obs, noise=make_noise(i, 10), model_actions=out, actions=None)

def test_make_noise_deterministic_and_distinct():
    assert np.array_equal(make_noise(3, 10), make_noise(3, 10))
    assert not np.array_equal(make_noise(3, 10), make_noise(4, 10))
    assert make_noise(0, 15).shape == (15, 32) and make_noise(0, 15).dtype == np.float32

def test_roundtrip_preserves_everything(tmp_path):
    save_fixtures(tmp_path, [_fx(0), _fx(1)], {"config": "pi05_libero"})
    fx, meta = load_fixtures(tmp_path)
    assert [f.id for f in fx] == ["f00", "f01"] and meta["config"] == "pi05_libero"
    p = fx[1].obs["prompt"]
    assert isinstance(p, str) and p == "pick up the bowl"
    assert fx[1].obs["observation/image"].dtype == np.uint8
    assert np.array_equal(fx[1].noise, make_noise(1, 10))
    assert np.array_equal(fx[1].model_actions, np.full((10, 32), 1, np.float32))
    assert fx[1].actions is None

def test_model_actions_by_id_requires_outputs():
    with pytest.raises(ValueError): model_actions_by_id([_fx(0, with_out=False)])
```

- [x] **Step 2: Run, expect failure** — `... pytest reference/tests/test_fixtures.py -v` → FAIL.
- [x] **Step 3: Implement `reference/fixtures.py`.**
- [x] **Step 4: Run, expect pass** → 3 passed.
- [x] **Step 5: Commit** — `git commit -m "feat(reference): golden fixture format"`

**Study:** why fixed noise is required for comparisons (primer §1.4: the output depends on the starting noise), and why fixtures hold *raw* inputs (so the engine can later test its own preprocessing).

---

### Task 5: openpi runner and smoke inference

**Files:**
- Create: `reference/openpi_runner.py`, `reference/smoke_openpi.py`
- Test: `reference/tests/test_openpi_runner.py` (all tests `@pytest.mark.slow`)

**Interfaces:**
- Consumes: `fixtures.make_noise`.
- Produces:
  - `load_policy(config_name: str) -> openpi.policies.policy.Policy`: `download.maybe_download(f"gs://openpi-assets/checkpoints/{config_name}")` then `policy_config.create_trained_policy`.
  - `prepare_observation(policy, obs: dict) -> openpi.models.model.Observation`: applies `policy._input_transform`, adds the batch dimension exactly as `Policy.infer` does (`jnp.asarray(x)[np.newaxis, ...]`), then `Observation.from_dict`. Uses private attributes on purpose; a comment says so and cites `third_party/openpi/src/openpi/policies/policy.py:68-95`.
  - `model_space_actions(policy, obs: dict, noise: np.ndarray, num_steps: int = 10) -> np.ndarray`: `(action_horizon, 32)` float32 from `policy._sample_actions(jax.random.key(0), observation, noise=noise[None], num_steps=num_steps)`. Blocks before converting.
  - `make_device_call(policy, obs: dict, noise: np.ndarray, num_steps: int) -> Callable[[], jax.Array]`: prepares the observation and puts the noise on device **once**, then returns a zero-arg closure that only calls the jitted `_sample_actions`. That's the device view from spec §6.
  - `peak_memory_bytes() -> int | None`: `jax.devices()[0].memory_stats().get("peak_bytes_in_use")`; `None` if unsupported.
  - Module rule: `openpi_runner.py` sets `os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")` **before** importing jax.
- `smoke_openpi.py --config pi05_libero`: loads the policy, runs `policy.infer(make_libero_example())` once, and prints the output action shape, `model_space_actions` shape, peak memory in GB, and openpi's own `policy_timing.infer_ms`.

- [x] **Step 1: Write failing tests**

```python
pytestmark = pytest.mark.slow

@pytest.fixture(scope="module")
def policy():
    return openpi_runner.load_policy("pi05_libero")

def test_preallocate_disabled():
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"

def test_model_space_shape_and_determinism(policy):
    obs = libero_policy.make_libero_example(); noise = make_noise(0, 10)
    a = openpi_runner.model_space_actions(policy, obs, noise)
    b = openpi_runner.model_space_actions(policy, obs, noise)
    assert a.shape == (10, 32) and a.dtype == np.float32
    assert np.array_equal(a, b)                       # same inputs + noise → same output

def test_noise_changes_output(policy):
    obs = libero_policy.make_libero_example()
    a = openpi_runner.model_space_actions(policy, obs, make_noise(0, 10))
    b = openpi_runner.model_space_actions(policy, obs, make_noise(1, 10))
    assert not np.allclose(a, b)

def test_device_call_matches_model_space(policy):
    obs = libero_policy.make_libero_example(); noise = make_noise(0, 10)
    out = openpi_runner.make_device_call(policy, obs, noise, num_steps=10)()
    assert np.array_equal(np.asarray(out)[0], openpi_runner.model_space_actions(policy, obs, noise))

def test_peak_memory_fits_card(policy):
    peak = openpi_runner.peak_memory_bytes()
    assert peak is None or peak < 10 * 1024**3
```

- [x] **Step 2: Run, expect failure** — `uv run --project third_party/openpi pytest reference/tests/test_openpi_runner.py -v -m slow` → FAIL (module missing).
- [x] **Step 3: Implement `reference/openpi_runner.py` and `reference/smoke_openpi.py`.** The first run downloads the checkpoint into `~/.cache/openpi` (several GB; ~83 GB free on disk).
- [x] **Step 4: Run, expect pass** — same command → 5 passed. Then run `uv run --project third_party/openpi python reference/smoke_openpi.py --config pi05_libero` and expect printed shapes `(10, 7)` (LIBERO output after transforms) and `(10, 32)`, plus a peak memory under 10 GB. Paste the printed lines into the commit message body.
- [x] **Step 5: Commit** — `git commit -m "feat(reference): openpi runner + smoke inference on 3080"`

**Study:** `prepare_observation` side by side with openpi's `Policy.infer` (`policy.py:68-106`); `sample_actions` in `pi0.py:217-279` (match each part to the diagram in primer §1.5). Explain why the device view prepares inputs once.

---

### Task 6: Golden fixtures from LIBERO frames

**Files:**
- Create: `reference/frames.py`, `reference/make_fixtures.py`
- Test: `reference/tests/test_frames.py`, `reference/tests/test_droid_mapping.py`

**Interfaces:**
- Consumes: `Fixture`, `save_fixtures`, `make_noise` (Task 4); `load_policy`, `model_space_actions` (Task 5).
- Produces:
  - `libero_frames(n: int = 32, episodes: Sequence[int] = (0, 1, 2, 3)) -> list[dict]`: raw LIBERO obs dicts from the `physical-intelligence/libero` LeRobot dataset, loading only those episodes (`LeRobotDataset(repo_id, episodes=list(episodes))`). Frames are spread evenly across the selected episodes. Dataset keys `image`, `wrist_image` and `state` map to `observation/image`, `observation/wrist_image` and `observation/state`. Images are converted to uint8 HWC 224×224 (LeRobot returns float CHW in [0, 1]). `prompt` = the frame's task string (`frame["task"]`, falling back to `dataset.meta.tasks[task_index]`).
  - `to_droid_obs(libero_obs: dict) -> dict`: `observation/exterior_image_1_left` ← `observation/image`, `observation/wrist_image_left` ← `observation/wrist_image`, `observation/joint_position` ← `state[:7]`, `observation/gripper_position` ← `state[7:8]`, `prompt` unchanged.
  - CLI: `make_fixtures.py --config {pi05_libero,pi05_droid} --device-label <str> [--n 32]` writes `results/fixtures/<config>/<device-slug>/`. Fixture ids are `f00`..`f31`, noise seed = index, and both `model_actions` and `actions` (`policy.infer(obs, noise=noise)["actions"]`) are filled. `meta.json` holds the `collect_metadata(...)` output plus `{"n": n, "episodes": [...]}`.

- [x] **Step 1: Write failing tests** (`slow`: they download a few dataset episodes)

```python
pytestmark = pytest.mark.slow

def test_libero_frames_format():
    fr = libero_frames(n=4, episodes=(0,))
    assert len(fr) == 4
    f = fr[0]
    assert f["observation/image"].shape == (224, 224, 3) and f["observation/image"].dtype == np.uint8
    assert f["observation/wrist_image"].shape == (224, 224, 3)
    assert f["observation/state"].shape == (8,)
    assert isinstance(f["prompt"], str) and len(f["prompt"]) > 0

def test_images_are_real_not_blank():
    f = libero_frames(n=1, episodes=(0,))[0]
    assert f["observation/image"].std() > 5           # a real scene, not zeros/constant

```

And a fast test (no download) in `reference/tests/test_droid_mapping.py`:

```python
def test_to_droid_obs_mapping():
    lib = {"observation/image": np.ones((224, 224, 3), np.uint8),
           "observation/wrist_image": np.zeros((224, 224, 3), np.uint8),
           "observation/state": np.arange(8.0), "prompt": "x"}
    d = to_droid_obs(lib)
    assert np.array_equal(d["observation/joint_position"], np.arange(7.0))
    assert np.array_equal(d["observation/gripper_position"], [7.0])
    assert d["observation/exterior_image_1_left"] is lib["observation/image"]
```

- [x] **Step 2: Run, expect failure** — `... pytest reference/tests/test_frames.py reference/tests/test_droid_mapping.py -v` → FAIL.
- [x] **Step 3: Implement `reference/frames.py` and `reference/make_fixtures.py`.**
- [x] **Step 4: Run, expect pass** → 3 passed (2 slow + 1 fast). Then generate fixtures:
```bash
uv run --project third_party/openpi python reference/make_fixtures.py --config pi05_libero --device-label gpu
uv run --project third_party/openpi python reference/make_fixtures.py --config pi05_droid  --device-label gpu
```
Expected: two directories, each with `meta.json` + 32 `.npz` files. Sanity check: run the libero command twice into a temp dir and confirm `compare_sets` between the runs gives `worst_max_abs == 0.0` (determinism on the same device). Record that result in the write-up.
- [x] **Step 5: Commit** — code only (fixtures are git-ignored): `git commit -m "feat(reference): LIBERO-frame golden fixtures"`

**Study:** look at a few fixture images (`PIL.Image.fromarray(...)`) and prompts so you know what the model is seeing. Why the DROID fixtures can reuse LIBERO frames (spec §8b: parity tests the math, not the task).

---

### Task 7: Baseline benchmark on the 3080

**Files:**
- Create: `reference/bench_openpi.py`

**Interfaces:**
- Consumes: `time_calls`, `summarize_ms`, `stage_split`, `collect_metadata`, `result_path`, `write_result` (Task 2); `load_policy`, `make_device_call`, `peak_memory_bytes` (Task 5); `load_fixtures` (Task 4).
- Produces: CLI `bench_openpi.py --config <name> --fixtures <dir> [--iters 200]` writing one JSON `result_path("phase1", device_kind, config, "baseline")` with results:
  - `device`: `{"num_steps_10": summary, "num_steps_1": summary, "stage_split": {...}}`, built with `make_device_call` on fixture `f00`. Each `num_steps` variant is warmed up separately.
  - `end_to_end`: summary of `policy.infer(obs, noise=noise)` cycling through all fixtures (each call converts the output to numpy, so it blocks naturally).
  - `openpi_reported_infer_ms`: summary of `policy_timing.infer_ms` from those same end-to-end calls (finding B7).
  - `peak_memory_bytes`.

- [x] **Step 1: Write a test for the result shape**

`reference/tests/test_bench_openpi.py`, `slow`: runs `main(["--config", "pi05_libero", "--fixtures", <libero gpu fixture dir>, "--iters", "20"])` with `results` redirected to `tmp_path` (`main` takes a `results_root: Path` argument, default `Path("results")`), loads the JSON, and asserts the keys `device.num_steps_10.p50`, `device.num_steps_1.p50`, `device.stage_split.prefix_ms`, `end_to_end.p99` and `openpi_reported_infer_ms.p50` exist; that `device.num_steps_10.p50 > device.num_steps_1.p50 > 0`; and that `metadata.config == "pi05_libero"`.

- [x] **Step 2: Run, expect failure** → FAIL (module missing).
- [x] **Step 3: Implement `reference/bench_openpi.py`.**
- [x] **Step 4: Run test, expect pass; then the real runs**
```bash
uv run --project third_party/openpi python reference/bench_openpi.py --config pi05_libero --fixtures results/fixtures/pi05_libero/gpu
uv run --project third_party/openpi python reference/bench_openpi.py --config pi05_droid  --fixtures results/fixtures/pi05_droid/gpu
```
Expected: two JSON files in `results/phase1/`. Sanity check against primer §2.5: on the 3080, prefix ≫ per-step × 10. If not, note it as a surprise for the write-up.
- [x] **Step 5: Commit** code + both JSONs — `git commit -m "feat(reference): openpi baseline benchmark; 3080 results"`

**Study:** open the JSON and find p50 vs. p99 for each view. Compare `openpi_reported_infer_ms` to `end_to_end`: if openpi's number is much smaller, you've seen async dispatch for yourself (primer §3.1). Check the prefix/per-step split against the estimate table in primer §2.5.

---

### Task 8: Profiler trace and hot-path table

**Files:**
- Create: `reference/trace_openpi.py`, `docs/phase1-baseline.md` (started here, finished in Task 10)

**Interfaces:**
- Consumes: `load_policy`, `make_device_call`.
- Produces: CLI `trace_openpi.py --config <name> --fixtures <dir> --out results/phase1/traces/<device-slug>-<config>`: warms up 6 calls, then records 5 calls inside `jax.profiler.trace(out)`, each wrapped in `jax.profiler.TraceAnnotation(f"infer_{i}")`. Prints the trace directory and the command to view it.

- [x] **Step 1: Run the trace**
```bash
uv run --project third_party/openpi python reference/trace_openpi.py --config pi05_libero \
  --fixtures results/fixtures/pi05_libero/gpu --out results/phase1/traces/gpu-pi05_libero
```
Expected: a directory containing a `*.xplane.pb` (and/or `*.trace.json.gz`).

- [x] **Step 2: Open and read it**

View with `uv run --project third_party/openpi --with xprof xprof --logdir results/phase1/traces` (or upload `*.trace.json.gz` to ui.perfetto.dev). In `docs/phase1-baseline.md`, record:
- the time for one `infer_i` span, split into the prefix region (SigLIP + Gemma 2B) vs. the 10 repeated suffix blocks;
- a top-10 device ops table (name, total ms over 5 calls, % of total, what part of the model it belongs to);
- idle gaps between device ops (total ms per call) and where they occur (inside the loop? between prefix and suffix?).

- [x] **Step 3: Commit** script + write-up draft — `git commit -m "feat(reference): profiler trace script; 3080 hot-path notes"`

**Study:** this is the most important study task. Sit with the trace. Find the 10 repeated suffix blocks by eye, find SigLIP, and find the biggest matmuls (fusions named like `fusion.N` or `dot`/`gemm`/`cutlass` kernels). Be able to point at the screen and say "this is where the time goes."

---

### Task 9: Colab TPU run (user runs the notebook cells; Claude prepares everything)

**Files:**
- Create: `reference/colab/setup_tpu.sh`, `docs/colab-tpu-runbook.md`

**Interfaces:**
- Consumes: all of `reference/`, unchanged. The scripts already detect the device through `jax.devices()`.
- Produces: TPU fixtures (`results/fixtures/<config>/tpu-.../`), TPU benchmark JSONs, a TPU trace, all copied to Google Drive and then into the local `results/`.

- [x] **Step 1: Write `setup_tpu.sh`**

It installs uv, clones openpi at the pinned commit into `third_party/openpi`, runs `GIT_LFS_SKIP_SMUDGE=1 uv sync`, then replaces the CUDA JAX build with the TPU one: `uv pip install "jax[tpu]==0.5.3"` and `uv pip uninstall` of any `jax-cuda12-*` packages. It exports `JAX_PLATFORMS=tpu` and prints `jax.devices()`. It's idempotent: re-running after a disconnect skips finished steps.

- [x] **Step 2: Write the runbook**

`docs/colab-tpu-runbook.md` holds copy-paste Colab cells in order:
1. Runtime → Change runtime type → TPU; record which TPU it reports.
2. Mount Drive; `git clone` this project from wherever it's hosted (or untar an uploaded copy).
3. `!bash reference/colab/setup_tpu.sh`.
4. `EXPECT_PLATFORM=tpu uv run --project third_party/openpi pytest reference/tests/test_env.py -v` → 3 passed.
5. `make_fixtures.py` for both configs with `--device-label tpu` (the same LIBERO frames, so the comparison is fair).
6. `bench_openpi.py` for both configs.
7. `trace_openpi.py` for `pi05_libero`.
8. Copy `results/` to Drive.

Include a "disconnected?" section: re-run cells 2–3, then continue from the last unfinished step.

- [x] **Step 3: Run it (user)**, then copy the results into the local `results/`.

Expected: TPU JSONs for both configs, TPU fixtures, one TPU trace. If no TPU runtime is available, mark this task blocked in the write-up and continue (spec §8b).

- [x] **Step 4: Commit** script, runbook and TPU JSONs — `git commit -m "feat(reference): Colab TPU runbook; TPU baseline results"`

**Study:** compare the TPU trace with the 3080 trace. Does the suffix take a bigger share on TPU, as primer §2.5 predicts? Note the TPU generation you got and look up its row in primer §2.4.

---

### Task 10: Noise floor and Phase 1 write-up

**Files:**
- Create: `reference/noise_floor.py`
- Modify: `docs/phase1-baseline.md`

**Interfaces:**
- Consumes: `load_fixtures`, `model_actions_by_id` (Task 4); `compare_sets` (Task 3); `write_result` (Task 2).
- Produces: CLI `noise_floor.py --a <fixture dir> --b <fixture dir> --label <str>` writing `results/phase1/noise-floor-<config>-<label>.json` with the `compare_sets` output, after checking that both sets have identical obs and noise per id (raises if not).

- [x] **Step 1: Write failing test** (fast, no GPU)

`reference/tests/test_noise_floor.py`: build two tiny fixture dirs with `save_fixtures` (same obs/noise; `model_actions` differing by a known amount), run `main([...])` with a `results_root` of `tmp_path`, and assert the JSON's `worst_max_abs` equals the known difference. A second test: fixture dirs whose noise differs for `f00` → `ValueError`.

- [x] **Step 2: Run, expect failure** → FAIL.
- [x] **Step 3: Implement `reference/noise_floor.py`.**
- [x] **Step 4: Run, expect pass; then the real comparison**
```bash
uv run --project third_party/openpi python reference/noise_floor.py \
  --a results/fixtures/pi05_libero/<tpu-slug> --b results/fixtures/pi05_libero/<gpu-slug> --label gpu-vs-tpu
```
(and the same for `pi05_droid`). Skip if Task 9 is blocked; record that instead.

- [x] **Step 5: Finish `docs/phase1-baseline.md`**

Sections: setup (hardware, versions, commits); results table (p50/p99 device + end-to-end, prefix, per-step, peak memory, per device × config); measured vs. primer §2.5 estimates with the ratio; B7 finding (openpi `infer_ms` vs. blocked timing); top kernels per device (from Task 8/9); noise floor; **the 3 largest gaps** between measured and ideal, each with a hypothesis that maps to a Phase 3 step (E1–E8); surprises.

- [x] **Step 6: Commit** — `git commit -m "docs: Phase 1 baseline write-up and noise floor"`

**Study:** the finished write-up. You should be able to answer: How far are we from the "speed of light"? Which part should Phase 3 attack first, and why?

---

## Phase 1 definition of done (spec §7, Phase 1)

- [x] p50/p99 (device and end-to-end) for `pi05_libero` and `pi05_droid` on the 3080 and a Colab TPU, saved as JSON with metadata. (Tasks 7, 9)
- [x] Prefix vs. per-step split on both devices. (Tasks 7, 9)
- [x] One trace per device with the top-kernel table in the write-up. (Tasks 8, 9)
- [x] Golden fixtures for both configs from both devices. (Tasks 6, 9)
- [x] Noise-floor numbers recorded. (Task 10)
- [x] Write-up compares to the estimates and names the 3 largest gaps. (Task 10)

## As-built notes

Where execution differed from the plan above, and why. Each change is in the code and covered by tests.

| # | Plan said | What was done | Why |
|---|---|---|---|
| 1 | `time_calls` warmup calls not blocked (Task 2 test) | Warmup calls are blocked too | Unfinished warmup work would spill into the first timed sample |
| 2 | `XLA_PYTHON_CLIENT_PREALLOCATE` set by each script | Also set in `reference/conftest.py` | So it applies before any test starts JAX |
| 3 | openpi's default checkpoint download | Anonymous gcsfs everywhere (`openpi_runner.py`) | Desktop: a stale gcloud login gave "401 Invalid Credentials". Colab: `gsutil` refused large multi-part files without compiled `crcmod` |
| 4 | openpi's default weight loading | Cast float32 → bf16 on the CPU, then move to the device | The default ran out of memory on the 10 GB 3080; weight values are identical |
| 5 | LIBERO frames used as-is | Resized 256 → 224 like openpi's LIBERO client | The dataset stores 256×256 frames |
| 6 | Same-device outputs expected bit-identical across runs | Recorded as a run-to-run noise floor | Two processes on the same 3080 differ by ~one bf16 rounding step (max_abs 0.0049 for `pi05_libero`) |
| 7 | Read the trace in Perfetto | Added `reference/trace_summary.py` (GPU and TPU traces) | No GUI on the build machine; TPU traces use the device's own clock |
| 8 | `git clone` on Colab | Tarball from `reference/colab/pack.sh`, with `UV_NO_SYNC=1` / `--no-sync` on every command | No git remote existed at the time; `uv run` would otherwise reinstall the CUDA build of JAX |
| 9 | `uv pip install -e .` in `setup_tpu.sh` | Pinned to openpi's `.venv` with `--python` | Colab points uv at its system Python 3.13 by default |
| 10 | — | Result files record the project commit from tarballs (`reference/COMMIT`, git `export-subst`) | A tarball has no `.git`, so the commit showed as "unknown" |
| 11 | Noise floor: GPU vs. TPU only | Also a `pi05_droid` 3080 run-to-run floor | DROID's GPU-vs-TPU gap (0.159) needed context: same-GPU runs differ by 0.259 |
