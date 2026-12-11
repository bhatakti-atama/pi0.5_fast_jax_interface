# Showcase and Replication Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** Tasks 1–6 done (2026-12-11). Task 7 (publish) waits for the user's approval.

**Goal:** Make the repo a landing page for the results (52.7 → 26.8 ms, same answers) and let anyone reproduce them from a GitHub clone with one Colab notebook.

**Architecture:**
- **Committed inputs.** openpi's recorded answers (`results/fixtures/<config>/{cpu,tpu}/`, ~38 MB) are committed so parity needs no openpi install.
- **Generated numbers.** `engine/tools/showcase.py` reads the committed result JSONs and writes the README's results table and an SVG chart. A test fails if the README's table differs from the generated one.
- **Reproduction.** `engine/colab/reproduce.sh` runs the E0 → E2 → E3 → E9 → E0 sweep with parity. `colab/reproduce.ipynb` clones the repo and calls it. `engine/tools/compare_run.py` prints the user's run next to the committed numbers.
- **Packaging the repo.** CI on every push; the README rewritten as a landing page, with the old README kept as `docs/project-log.md`; an MIT LICENSE; `CITATION.cff`.

**Tech Stack:** Python 3.12, uv, JAX 0.12.1, pytest, matplotlib (optional `charts` group), GitHub Actions, Colab (TPU v5e-1).

**Spec:** [docs/superpowers/specs/2026-12-11-showcase-replication-design.md](../specs/2026-12-11-showcase-replication-design.md). Project skills: `benchmark` (metadata, comparability), `colab-tpu` (Task 4), `study-notes` (each task's note), `dataviz` (Task 2's chart).

## Global Constraints

- Every number in the README comes from a committed file under `results/`; the README results table is generated, never typed.
- No change to the engine's math, options or defaults.
- Model weights are never committed or redistributed.
- LIBERO frames: CC-BY 4.0, attribution to the LIBERO paper (arXiv 2306.03310) wherever the fixtures are described.
- License: MIT. Copyright holder: `bhatakti-atama` (the GitHub owner; builder's call, the user can change it).
- The history stays: the old README content moves to `docs/project-log.md` unchanged except for its title and a link back.
- Honesty lines in the README: measured on a TPU v5e-1 at batch size 1; ~9.5 ms of the gain is the newer compiler (E0); a v5e-1 may need a paid Colab plan.
- Pushing commits and tags to GitHub happens only after the user approves it (Task 7).

## Review Focus

1. **A fresh clone** (no ignored files, no `~/.cache/openpi`) → the CPU tests and the TPU precheck pass. *(Task 5: clean-clone run)*
2. **A reproduction on a non-v5e TPU** → `compare_run` still prints, labels the device, and says the committed numbers are from `TPU v5 lite` and not comparable. *(Task 4 test)*
3. **A result file updated later** (e.g. a new E9 run) → the README table test fails until the README is regenerated. *(Task 6 test)*
4. **A broken relative link** in the README or `docs/project-log.md` (files moved by this plan) → a test fails. *(Task 6 test)*
5. **The example on a machine without a TPU** → runs on CPU (slow, ~10 GB RAM) and says so, rather than failing. *(Task 3: the docstring and the README say it; the test runs it on the tiny engine)*

---

### Task 1: Commit the parity fixtures

**Files:**
- Modify: `.gitignore` (replace `results/fixtures/` with `results/fixtures/*/*`, `!results/fixtures/*/cpu/`, `!results/fixtures/*/tpu/`)
- Create: `results/fixtures/README.md` (what each set is; made by `reference/make_fixtures.py` from openpi at commit `reference/COMMIT`; 32 LIBERO frames, CC-BY 4.0, cite arXiv 2306.03310; droid sets reuse the same frames)
- Create: `engine/tests/test_showcase.py`

- [ ] **Step 1: Write the failing test**

```python
@pytest.mark.parametrize("config", ["pi05_libero", "pi05_droid"])
@pytest.mark.parametrize("device", ["cpu", "tpu"])
def test_parity_fixtures_are_tracked(config, device):
    files = git_ls_files(f"results/fixtures/{config}/{device}")
    assert "meta.json" in files and sum(f.endswith(".npz") for f in files) == 32

def test_large_fixture_sets_stay_untracked():
    assert git_ls_files("results/fixtures/pi05_libero/activations") == []
```
(`git_ls_files(path) -> list[str]` of basenames, a helper in the test file.)

- [ ] **Step 2: Run:** `cd engine && uv run pytest tests/test_showcase.py -v` → FAIL (nothing tracked).
- [ ] **Step 3:** Change `.gitignore`, write `results/fixtures/README.md`, and `git add` the four sets.
- [ ] **Step 4: Run** the same command → PASS. Also run `git count-objects -vH` and record the size added in the commit message.
- [ ] **Step 5: Commit:** `data: commit openpi's CPU and TPU parity fixtures (both configs, ~38 MB) so parity needs no openpi install`

**Study:** why commit only `cpu/` and `tpu/`? (They hold openpi's answers; `activations/` and `model_inputs/` are only for debugging stage by stage.)

---

### Task 2: Generated results table and chart

**Files:**
- Create: `engine/tools/showcase.py`
- Modify: `engine/pyproject.toml` (`[project.optional-dependencies] charts = ["matplotlib"]`; refresh `uv.lock`)
- Create (generated): `docs/assets/latency.svg`, `docs/assets/results-table.md`
- Test: `engine/tests/test_showcase.py`

**Interfaces:**
- Produces:
  - `STEPS: list[tuple[str, str, str]]`: (label, phase dir, file label), in order: `("openpi (stock, JAX 0.5.3)", "phase1", "baseline")`, `("E0 parity engine", "phase3", "e0")`, `("E2 skip empty camera", "phase3", "e2")`, `("E3 prompt buckets", "phase3", "e3")`, `("E9 precomputed adaRMS", "phase3", "e9")`.
  - `Row(NamedTuple)`: `label, libero_p50, libero_p99, droid_p50, droid_p99, prefix_ms, per_step_ms` (the last two are libero's `stage_split`).
  - `load_rows(results_root: Path) -> list[Row]` reads `tpu-v5-lite-<config>-<file label>.json` → `results.device.num_steps_10`.
  - `results_table_md(rows) -> str`: a markdown table with columns Step | libero p50 / p99 | droid p50 / p99 | vs openpi (libero). Two decimals, ms. The last column is `1.00×` for openpi and `52.70 / p50` after that.
  - `render_chart(rows, path: Path) -> None`: horizontal stacked bars, prefix vs 10 steps, libero, with a dashed line at the 30 ms target. Styled per the `dataviz` skill.
  - `main(argv)`: `--results ../results --out ../docs/assets`; writes both files.

- [ ] **Step 1: Write the failing tests**

```python
def test_load_rows_reads_committed_results():
    rows = showcase.load_rows(RESULTS)
    assert [r.label for r in rows][0].startswith("openpi") and len(rows) == 5
    assert rows[0].libero_p50 == pytest.approx(52.70, abs=0.01)
    assert rows[-1].libero_p50 == pytest.approx(26.79, abs=0.01)
    assert rows[-1].droid_p50 == pytest.approx(27.39, abs=0.01)

def test_table_has_every_step_and_speedup():
    md = showcase.results_table_md(showcase.load_rows(RESULTS))
    assert "26.79 / 27.05" in md and "1.97×" in md and md.count("\n|") >= 6

def test_render_chart_writes_svg(tmp_path):
    pytest.importorskip("matplotlib")
    showcase.render_chart(showcase.load_rows(RESULTS), tmp_path / "c.svg")
    text = (tmp_path / "c.svg").read_text()
    assert text.startswith("<?xml") and "E9" in text
```

- [ ] **Step 2: Run:** `cd engine && uv run --extra charts pytest tests/test_showcase.py -v` → the three new tests FAIL (no module).
- [ ] **Step 3:** Implement `showcase.py` and generate: `uv run --extra charts python -m tools.showcase`.
- [ ] **Step 4: Run** the tests → PASS. Open `docs/assets/latency.svg` and check it reads correctly (label order, target line, units).
- [ ] **Step 5: Commit:** `feat(tools): generate the results table and latency chart from the committed result files`

**Study:** why generate the table instead of typing it? (Review Focus 3: one source of truth.)

---

### Task 3: A runnable "use it" example

**Files:**
- Create: `engine/examples/__init__.py`, `engine/examples/run_engine.py`
- Test: `engine/tests/test_example.py`

**Interfaces:**
- Produces: `run(engine: Pi05Engine, obs: dict, noise: np.ndarray, repeats: int = 5) -> tuple[np.ndarray, list[float]]` (the robot actions and each call's wall time in ms), and `main(argv)` (`--config pi05_libero`, `--fixtures ../results/fixtures/<config>/tpu`): it loads the engine, runs `warmup()`, calls `run` on fixture 0, and prints the action shape and the timings. The docstring says: on a CPU this works but is slow and needs ~10 GB RAM; the first run downloads the checkpoint (~12 GB).

- [ ] **Step 1: Write the failing test**

```python
def test_run_returns_actions_and_timings():
    eng = tiny_engine()
    actions, ms = run_engine.run(eng, {"seed": 0}, np.zeros((4, 32), np.float32), repeats=3)
    assert actions.shape == (4, 7) and len(ms) == 3 and all(t > 0 for t in ms)
```

- [ ] **Step 2: Run:** `cd engine && uv run pytest tests/test_example.py -v` → FAIL.
- [ ] **Step 3:** Implement `run` and `main` (≤ 40 lines; the README quotes `run`'s body).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit:** `feat(engine): runnable example: load, warm up, infer`

---

### Task 4: One-command reproduction on Colab

**Files:**
- Create: `engine/colab/reproduce.sh`, `colab/reproduce.ipynb`, `engine/tools/compare_run.py`
- Test: `engine/tests/test_colab_scripts.py`, `engine/tests/test_compare_run.py`

**Interfaces:**
- Consumes: Task 2's `load_rows`; the sweep's result JSON (`results.variants[<name>].num_steps_10.p50`, `.passed`, `metadata.device_kind`).
- Produces:
  - `reproduce.sh [config ...]` (default `pi05_libero`): `bash engine/colab/setup_engine_tpu.sh`, then per config `bench.sweep --variants e0 e2 e3 e9 e0 --label reproduce-sweep` against the committed TPU fixtures and floor, then `python -m tools.compare_run`. It never uses Drive.
  - `compare_run.main(argv)`: `--results ../results`. For each `*-reproduce-sweep.json`, it prints one line per variant: `your p50`, `committed p50`, `parity PASS/FAIL`. If the run's `device_kind` isn't `TPU v5 lite`, it prints `not comparable: committed numbers are from TPU v5 lite` and compares only within the run (each variant vs `e0`).
  - Notebook cells:
    1. Show the TPU type.
    2. `git clone --depth 1 --branch v0.1.0 https://github.com/bhatakti-atama/pi0.5_fast_jax_interface.git /content/pi05`.
    3. The environment (`UV_NO_SYNC=1`, `JAX_PLATFORMS=tpu`, PATH), as in the runbook.
    4. `!bash engine/colab/reproduce.sh` (add `pi05_droid` to also run droid).
    5. Expected output and time.

- [ ] **Step 1: Write the failing tests**

```python
def test_reproduce_script_sweeps_all_steps_without_drive():
    text = REPRODUCE.read_text()
    assert "--variants e0 e2 e3 e9 e0" in text and "setup_engine_tpu.sh" in text
    assert "drive" not in text.lower() and "tools.compare_run" in text

def test_notebook_clones_pinned_tag_and_runs_script():
    nb = json.loads(NOTEBOOK.read_text())
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert "--branch v0.1.0" in src and "engine/colab/reproduce.sh" in src and "drive.mount" not in src

def test_compare_run_matches_on_v5e(tmp_path, capsys): ...   # a fake sweep JSON with device_kind "TPU v5 lite" → "committed" values printed
def test_compare_run_flags_other_tpu(tmp_path, capsys): ...  # device_kind "TPU v6 lite" → "not comparable" in output
```

- [ ] **Step 2: Run:** `cd engine && uv run pytest tests/test_colab_scripts.py tests/test_compare_run.py -v` → the new tests FAIL.
- [ ] **Step 3:** Write the script, the notebook and `compare_run.py`. Add a "Reproduce from GitHub" section at the top of `docs/colab-tpu-runbook.md` pointing to the notebook.
- [ ] **Step 4: Run** → PASS. Also run `bash -n engine/colab/reproduce.sh`.
- [ ] **Step 5: Commit:** `feat: one-command Colab reproduction from a GitHub clone (sweep E0→E9 with parity, compare with committed numbers)`

**Note:** the notebook can't be exercised until the tag exists on GitHub (Task 7). The user runs it once after publishing.

---

### Task 5: CI and a clean-clone check

**Files:**
- Create: `.github/workflows/tests.yml`

- [ ] **Step 1:** Write the workflow. On push and PR, on `ubuntu-latest`: install uv (`astral-sh/setup-uv`), then `uv sync --project engine`, then in `engine/` run `uv run pytest -m "not checkpoint" -q` and `uv run python -m tools.precheck_tpu`.
- [ ] **Step 2: Clean-clone check (Review Focus 1):** `git clone . <scratch>/clean && cd <scratch>/clean/engine && uv sync && uv run pytest -m "not checkpoint" -q && uv run python -m tools.precheck_tpu`
  Expected: all pass, 26 `OK` lines, no file read from outside the clone. If a test reads an ignored file, fix the test or commit the file, and record a ruling.
- [ ] **Step 3: Commit:** `ci: run the CPU tests and the TPU precheck on every push`

---

### Task 6: README landing page, project log, license, citation

**Files:**
- Create: `docs/project-log.md` (the current README, retitled "Project log", with a link back to the README; relative links fixed for the `docs/` location)
- Rewrite: `README.md`
- Create: `LICENSE` (MIT, 2026, bhatakti-atama), `CITATION.cff`
- Test: `engine/tests/test_showcase.py`

README sections, in the spec's order:
1. Headline and badges (CI, Open in Colab, MIT).
2. Chart (`docs/assets/latency.svg`).
3. Results table: the contents of `docs/assets/results-table.md`, between `<!-- results-table -->` markers.
4. How (one line per step).
5. What's left (from phase3-results § E9, with estimates marked).
6. Reproduce (the notebook; local CPU commands).
7. Use it (`run` from Task 3).
8. Docs map.
9. Licenses and data (MIT; weights under openpi / Gemma terms, not redistributed; LIBERO CC-BY 4.0).
10. Citation and acknowledgements.

- [ ] **Step 1: Write the failing tests**

```python
def test_readme_table_is_generated():
    readme = (ROOT / "README.md").read_text()
    block = readme.split("<!-- results-table -->")[1]
    assert block.strip() == showcase.results_table_md(showcase.load_rows(RESULTS)).strip()

@pytest.mark.parametrize("doc", ["README.md", "docs/project-log.md"])
def test_relative_links_resolve(doc):
    for target in relative_links(ROOT / doc):   # markdown links without a scheme, anchors stripped
        assert (ROOT / doc).parent.joinpath(target).exists(), target

def test_license_is_mit():
    assert (ROOT / "LICENSE").read_text().startswith("MIT License")
```

- [ ] **Step 2: Run:** `cd engine && uv run pytest tests/test_showcase.py -v` → FAIL.
- [ ] **Step 3:** Write the files.
- [ ] **Step 4: Run** the whole CPU suite: `uv run pytest -m "not checkpoint" -q` → all pass.
- [ ] **Step 5: Commit:** `docs: README as a landing page (results, chart, what's left, reproduce, use); project log; MIT license; citation`

**Study:** the README's "What's left" section. Check yourself: which remaining gain is lossless and which needs the lossy procedure?

---

### Task 7: Publish (only with the user's approval)

- [ ] **Step 1:** Show the user the commit list (`git log origin/main..main --oneline`) and the size of the push.
- [ ] **Step 2:** With their OK: `git push origin main`, then `git tag -a v0.1.0 -m "E9: 26.8 ms p50 on TPU v5e, same answers as openpi"` and `git push origin v0.1.0`.
- [ ] **Step 3:** Check that CI passes on GitHub (`gh run list --limit 1`) and that the README renders (chart, badges).
- [ ] **Step 4:** Ask the user to run the notebook once from the badge, and to send back `compare_run`'s output.
