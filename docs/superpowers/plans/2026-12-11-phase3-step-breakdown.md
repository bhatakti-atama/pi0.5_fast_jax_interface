# Phase 3 — Denoising Step Breakdown Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** planned (2026-12-11). Scope: analysis only. No engine change, no Colab run.

**Goal:** Find out where one denoising step's 1.37 ms goes, kernel by kernel: how many bytes each kernel moves, at what rate, and from which line of `gemma.py`. Compare those bytes to a byte budget computed from the model's shapes, so the next optimization step is chosen from data.

**Architecture:**
- **Input.** A new script, `engine/bench/step_breakdown.py`, reads a TPU profiler trace that already exists: the E3 libero 10-step trace from 2026-12-10, under `results/phase3/traces/` (gitignored, on disk locally).
- **What the trace already holds.** Every TPU op event in it carries `bytes_accessed`, `model_flops`, `hlo_category` and `source` (file:line) in its `args`. The compiled program has the denoising step as a `while` op that runs `num_steps` times per inference (`while.57` in this trace, inside the loop `while.59`).
- **What the script does.** It finds those step windows, groups the ops inside them by source line, and writes one result JSON. It then compares the bytes to `byte_budget(cfg)`, which says what one step *must* read.
- **Where it runs.** On the CPU. The tool only parses JSON.

**Tech Stack:** Python 3.12, uv, JAX 0.12.1 (only for the config import), pytest.

**Spec:** [docs/superpowers/specs/2026-12-04-pi05-tpu-inference-engine-design.md](../specs/2026-12-04-pi05-tpu-inference-engine-design.md): §4.2 (suffix estimate), §4.3 B3, §6 benchmark protocol (rules 6 and 9), §8 "No feature loss; memory-traffic optimizations first". Background: [docs/phase3-results.md](../../phase3-results.md) § E3, "What E3 tells the next step" item 3 ("trace one step in detail"). Project skills: `benchmark` (metadata, result format), `study-notes` (every task).

**Working style (spec §8):** Claude writes the code; the user studies it. Every task ends with a **Study** note.

## What a probe of the trace already showed (read this first)

A throwaway script run while writing this plan (2026-12-11) gave the following for the E3 libero trace, one step (`while.57`):

| | Value |
|---|---|
| Ops per step | 432 |
| Time per step (sum of op times) | 1.366 ms |
| Bytes moved | **0.90 GB** |
| Achieved rate | **660 GB/s** (81% of the 819 GB/s peak; Phase 2's practical rate is ~700) |
| Biggest rows | `gemma.py:114` (MLP down + up) 305 MB, `gemma.py:59` (adaRMS `cond @ kernel`) **227 MB**, `gemma.py:113` 153 MB, `gemma.py:106` 85 MB, `gemma.py:85` 77 MB |

**What this means.**
- **The step is not reading its weights slowly.** It reads more bytes than the E3 write-up assumed, at close to the practical rate.
- **The 0.62 GB figure in the spec, primer and results leaves out the adaRMS kernels.** Each layer has two of them (1024 × 3072, bf16), about 0.23 GB per step in total.
- **This changes the next step's estimate.** The E3 write-up's "~4.9 ms from faster weight streaming" doesn't hold.

The plan turns the probe into a tested tool and a recorded result, then corrects the docs.

**A lead for the step after this one (not part of this plan).** The adaRMS modulation (`cond @ kernel + bias`) depends only on the timestep `t`, and the `t` schedule is fixed by `num_steps`. It is the same for every request. Task 4 writes this up as an open question for the user; it doesn't build anything.

## Global Constraints

- Results go to `results/phase3/<device-slug>-<config>-<label>.json` as `{"metadata": {...}, "results": {...}}` (benchmark skill). The metadata comes from the trace's own result file (`results/phase3/tpu-v5-lite-pi05_libero-e3-trace-summary.json`: device kind, JAX version, commit `687070d…`, `LIBTPU_INIT_ARGS`, date), plus `source_trace` and `analysis_commit`.
- Times are the profiler's on-device op times. Label them "trace time", never "p50". The benchmark protocol's p50 isn't reproduced here.
- Every reported number sits next to its ideal (benchmark rule 9): bytes against `byte_budget`, GB/s against the 819 GB/s peak and the ~700 GB/s practical rate (Phase 2).
- `bytes_accessed` is XLA's cost-model count of what each op reads and writes in HBM. It isn't a hardware counter. Say so wherever the bytes are reported.
- No engine code changes. `engine/models/` stays untouched.

## Review Focus

1. **A trace from a different program** (the 1-step trace, or one where no `while` family, or several, repeats exactly `num_steps` times per run) → `ValueError` naming each `while` family and its count per run. Never a table from the wrong window. *(Task 1 test)*
2. **Ops with no `source` arg** (XLA-generated copies and formatting) → grouped under source `"?"`, never dropped. The table's total bytes must equal the sum over all ops in the windows. *(Task 1 test)*
3. **A `while`/`conditional`/`call` op inside a step window** → its bytes aren't added (its body's ops already count them), and its time is exclusive (body time subtracted). *(Task 1 test)*
4. **A GPU/CPU trace** (no `XLA Modules` row) → `ValueError("step_breakdown needs a TPU trace …")`. An op without `bytes_accessed` counts as 0 bytes and is counted in `ops_without_bytes`. *(Task 1 test)*
5. **A zero-time row** → `gb_per_s` is `None`, not a division error. *(Task 1 test)*

---

### Task 1: Step windows and the per-line table

**Files:**
- Create: `engine/bench/step_breakdown.py`
- Test: `engine/tests/test_step_breakdown.py`

**Interfaces:**
- Consumes: `trace_summary.load_trace_events(path) -> list[dict]`, `trace_summary.kernel_family(name) -> str`, `trace_summary._exclusive_durations(ops) -> list[float]` (all in `reference/trace_summary.py`, on the engine's pytest path).
- Produces:
  - `CONTROL_FLOW: frozenset[str] = frozenset({"while", "conditional", "call"})`: `hlo_category` values whose bytes are not counted.
  - `device_rows(events: list[dict]) -> tuple[list[dict], list[dict]]`: (module runs, ops) from the device's `XLA Modules` / `XLA Ops` threads, each sorted by `ts`.
  - `step_windows(modules: list[dict], ops: list[dict], num_steps: int) -> list[tuple[float, float, int]]`: `(start_us, end_us, id(while_event))` for every step instance. The step is the single `while` family (by `kernel_family`) with exactly `num_steps` instances inside every module run. `len == len(modules) * num_steps`.
  - `step_table(ops: list[dict], windows) -> dict` with keys `n_steps, ops_per_step, ms_per_step, mb_per_step, gb_per_s, ops_without_bytes, rows`. Each row has `source` (basename:line or `"?"`), `category`, `count_per_step`, `ms_per_step`, `mb_per_step`, `gflop_per_step`, `gb_per_s` (`None` if time is 0), `pct_of_step_time`, `example` (first op's `long_name`, cut to 300 chars). Rows are sorted by `ms_per_step`, largest first.

Units: trace `ts`/`dur` are µs. `mb` = 1e6 bytes and `gb_per_s` = bytes / s / 1e9, so 6000 B in 6 µs is 1.0 GB/s. An op is in a window if `start <= ts < end` and it isn't the window's own `while` event.

- [ ] **Step 1: Write the failing tests**

Build a synthetic trace with a helper `_trace(ops: list[tuple[name, ts, dur, args]], modules: list[tuple[ts, dur]])`. It emits `process_name` `/device:TPU:0` (pid 1), `thread_name` `XLA Modules` (tid 1) and `XLA Ops` (tid 2), plus `ph: "X"` events. Base layout: one module run 0–100 µs; the outer `while.9` 5–95; three `while.7` steps at 10–30, 30–50, 50–70. Each step holds `fusion.1` (source `/x/gemma.py:59`, `loop fusion`, dur 2, bytes 1000, flops 10) and `fusion.2` (source `/x/gemma.py:114`, `convolution fusion`, dur 6, bytes 6000).

```python
def test_step_windows_finds_the_repeated_while():          # num_steps=3 → 3 windows: (10,30), (30,50), (50,70)
def test_step_windows_rejects_wrong_num_steps():           # num_steps=4 → ValueError whose message has "while.7" and "while.9"
def test_device_rows_rejects_a_trace_without_modules():    # no "XLA Modules" thread → ValueError matching "needs a TPU trace"
def test_step_table_groups_by_source_line():
    # rows[0]: source "gemma.py:114", count_per_step 1, ms_per_step 0.006, mb_per_step 0.006,
    #          gb_per_s 1.0, pct_of_step_time 75.0; n_steps 3, ops_per_step 2, mb_per_step 0.007
def test_step_table_keeps_ops_without_source():            # op with no "source" → row source "?"; total bytes unchanged
def test_step_table_skips_control_flow_bytes():            # a nested "while" (bytes 10**9, wrapping fusion.2) adds 0 MB; its own time is exclusive
def test_step_table_counts_ops_without_bytes():            # op lacking bytes_accessed → 0 bytes, ops_without_bytes == 1 per step
def test_step_table_zero_time_row():                       # dur 0 op → its row's gb_per_s is None
```

- [ ] **Step 2: Run them to see them fail**

Run: `cd engine && uv run pytest tests/test_step_breakdown.py -v`
Expected: FAIL (`ModuleNotFoundError: bench.step_breakdown`)

- [ ] **Step 3: Implement `device_rows`, `step_windows`, `step_table`**

Reuse `_exclusive_durations` per op row for time (the same nesting rule as `trace_summary.summarize`, so the two tools agree). The module docstring explains, for the user:
- what one denoising step is in the compiled program (a `while` op running `num_steps` times);
- why bytes ÷ time is the number that matters for a memory-bound step (primer §2.2).

- [ ] **Step 4: Run the tests**

Run: `cd engine && uv run pytest tests/test_step_breakdown.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add engine/bench/step_breakdown.py engine/tests/test_step_breakdown.py
git commit -m "feat(engine): step_breakdown finds the denoising step in a TPU trace and tables its ops by source line"
```

**Study:** read `step_windows`, then `step_table`. *Check yourself:* why can't per-step time just be the total trace time ÷ 10? Why would counting a `while` op's bytes double-count?

---

### Task 2: The byte budget

**Files:**
- Modify: `engine/bench/step_breakdown.py`
- Test: `engine/tests/test_step_breakdown.py`

**Interfaces:**
- Consumes: `models.pi05.config.get_config(name) -> Pi05Config` (fields `expert: GemmaConfig` with `width, depth, mlp_dim, num_heads, num_kv_heads, head_dim`).
- Produces: `byte_budget(cfg: Pi05Config, prefix_len: int) -> dict[str, int]`. These are the bytes one denoising step must read, with bf16 (2 bytes) everywhere, as the trace shows for the expert's stacked weights. Keys: `attention` (q, kv, o), `mlp` (gating, linear), `adarms` (2 per layer, kernel `width × 3·width` + bias `3·width`, plus the final norm's kernel and bias), `kv_cache` (`depth × prefix_len × num_kv_heads × head_dim × 2 (k, v) × 2 B`), `total`. Action in/out and the time MLP (< 5 MB) are left out, and the docstring says so.

- [ ] **Step 1: Write the failing test** (`pi05_libero`, `prefix_len=544`: 512 image tokens + bucket 32)

```python
def test_byte_budget_pi05_libero():
    b = step_breakdown.byte_budget(get_config("pi05_libero"), prefix_len=544)
    assert b["attention"] == 169_869_312        # q 75_497_472 + kv 18_874_368 + o 75_497_472
    assert b["mlp"] == 452_984_832              # gating 301_989_888 + linear 150_994_944
    assert b["attention"] + b["mlp"] == 622_854_144   # the old "0.62 GB"
    assert b["adarms"] == 233_011_200           # layers 226_492_416 + 221_184, final 6_291_456 + 6_144
    assert b["kv_cache"] == 10_027_008
    assert b["total"] == 865_892_352
```

- [ ] **Step 2: Run it to see it fail**

Run: `cd engine && uv run pytest tests/test_step_breakdown.py::test_byte_budget_pi05_libero -v`
Expected: FAIL (`AttributeError: byte_budget`)

- [ ] **Step 3: Implement `byte_budget`** from the config fields only. The docstring names each `gemma.py` line that reads the group (`_qkv`, `_attend`'s `o`, `_mlp`, `ada_rms_norm`).

- [ ] **Step 4: Run the tests**

Run: `cd engine && uv run pytest tests/test_step_breakdown.py -v`
Expected: 9 passed

- [ ] **Step 5: Commit**

```bash
git add engine/bench/step_breakdown.py engine/tests/test_step_breakdown.py
git commit -m "feat(engine): byte budget for one denoising step, including the adaRMS kernels"
```

**Study:** *Check yourself:* why is the adaRMS kernel `width × 3·width`? What three vectors come out of it, and what does each do?

---

### Task 3: CLI, result file and the run on the E3 trace

**Files:**
- Modify: `engine/bench/step_breakdown.py`
- Test: `engine/tests/test_step_breakdown.py`
- Create (by running): `results/phase3/tpu-v5-lite-pi05_libero-e3-step-breakdown.json`

**Interfaces:**
- Consumes: Tasks 1–2; `benchlib.result_path`, `benchlib.write_result`, `benchlib._git_commit`.
- Produces:
  - `run(trace: Path, summary_json: Path, *, config: str, prefix_len: int, num_steps: int = 10, label: str = "e3-step-breakdown", results_root: Path, top: int = 25) -> Path`.
  - `main(argv)` with flags `--trace` (required), `--summary` (required), `--config` (default `pi05_libero`), `--prefix-len` (required), `--num-steps`, `--label`.
  - The result file's `results` keys: `step` (the `step_table` output, `rows` cut to `top`), `budget`, `budget_ratio` (`mb_per_step × 1e6 / budget.total`), `ideal_ms_per_step` (`budget.total / 819e9 × 1e3`, and at 700e9 as `practical_ms_per_step`), `cross_check`.
  - `cross_check` holds `trace_ms_per_step_from_split`. That is the stage split (benchmark rule 6) applied to the trace summary: `(num_steps_10.wall_ms_per_call − num_steps_1.wall_ms_per_call) / 9`.
  - `metadata` = the summary JSON's metadata plus `label`, `source_trace` (path relative to the project root), `analysis_commit`.

- [ ] **Step 1: Write the failing test**

```python
def test_run_writes_result_with_source_metadata(tmp_path):
    # Write the Task 1 synthetic trace as a .trace.json.gz and a summary JSON with
    # metadata {"device_kind": "TPU v5 lite", "project_commit": "abc", ...} and wall_ms_per_call 1.0 / 0.4.
    path = step_breakdown.run(trace, summary, config="pi05_libero", prefix_len=544, num_steps=3, results_root=tmp_path)
    data = json.loads(path.read_text())
    assert path.name == "tpu-v5-lite-pi05_libero-e3-step-breakdown.json"
    assert data["metadata"]["project_commit"] == "abc" and "source_trace" in data["metadata"]
    assert set(data["results"]) == {"step", "budget", "budget_ratio", "ideal_ms_per_step", "practical_ms_per_step", "cross_check"}
    assert data["results"]["cross_check"]["trace_ms_per_step_from_split"] == pytest.approx(0.6 / 9)
```

- [ ] **Step 2: Run it to see it fail**

Run: `cd engine && uv run pytest tests/test_step_breakdown.py::test_run_writes_result_with_source_metadata -v`
Expected: FAIL (`AttributeError: run`)

- [ ] **Step 3: Implement `run` and `main`.** They print a table like `trace_engine`'s: one header line with the totals vs budget and ideal, then the top rows as ms, MB, GB/s, count and source.

- [ ] **Step 4: Run the whole engine suite**

Run: `cd engine && uv run pytest -q`
Expected: all pass (TPU-only tests skip on CPU, as before)

- [ ] **Step 5: Run it on the real E3 trace**

```bash
cd engine && uv run python -m bench.step_breakdown \
  --trace ../results/phase3/traces/tpu-v5-lite-pi05_libero-e3-trace-summary-10step/plugins/profile/*/*.trace.json.gz \
  --summary ../results/phase3/tpu-v5-lite-pi05_libero-e3-trace-summary.json \
  --config pi05_libero --prefix-len 544
```

Expected (from the probe): `n_steps` 50, `ops_per_step` 432, `ms_per_step` ≈ 1.366, `mb_per_step` ≈ 902, `gb_per_s` ≈ 660, `budget_ratio` ≈ 1.04; the `gemma.py:59` row ≈ 227 MB (budget: the layer adaRMS kernels, 226.5 MB). `cross_check` should be within 2% of `ms_per_step`; if not, stop and find out why before writing anything up.

- [ ] **Step 6: Commit**

```bash
git add engine/bench/step_breakdown.py engine/tests/test_step_breakdown.py results/phase3/tpu-v5-lite-pi05_libero-e3-step-breakdown.json
git commit -m "results: E3 denoising step breakdown (0.90 GB per step at ~660 GB/s; adaRMS kernels are 0.23 GB of it)"
```

**Study:** open the result JSON next to `gemma.py:55-62` and `:104-114`. *Check yourself:* which rows run under 300 GB/s, and does their total time matter? How much of the step could faster streaming alone still win (`ms_per_step` vs `practical_ms_per_step`)?

---

### Task 4: Write-up and corrected estimates

**Files:**
- Modify: `docs/phase3-results.md`: new section `## Denoising step breakdown (2026-12-11)` after E3. Also add a dated correction note under E3's "Where E3 stands against the ideal" and "What E3 tells the next step" item 2. Don't rewrite the E3 text; it stays as written then.
- Modify: `docs/primer.md:256`: bytes per step ≈ 0.87 GB (0.62 GB attention + MLP, 0.23 GB adaRMS, ~10 MB KV cache), keeping the old estimate for comparison (study-notes skill).
- Modify: the spec §4.2 suffix row and §4.3 B3. Add one dated note each (the adaRMS kernels were missing; measured 0.90 GB per step).
- Modify: `docs/study-notes.md`: new section for this step. Add a pointer to it at the 0.62 GB figures in lines ~175, ~606–609 and ~801.

- [ ] **Step 1: Write the results section.** It covers:
  - **Method:** the existing trace, no new run; XLA's byte counts, not hardware counters.
  - **Budget table:** budget vs measured bytes by group, matched by source line by hand: attention, MLP, adaRMS, KV cache, other.
  - **Top rows:** the top 10 with GB/s.
  - **The revised ideal:** 10 × 0.866 GB at 819 GB/s ≈ 10.6 ms vs 13.7 ms measured, about 1.29×, not 1.77×. Also give it at ~700 GB/s.
  - **What this tells the next step:** take the numbers from the result file, not this plan.
- [ ] **Step 2: Write the open question for the user.** The adaRMS modulation (and the time MLP) depends only on `t`, and the `t` schedule is fixed per `num_steps`. Precomputing it once per compiled step count would remove ~0.23 GB of reads per step, about 0.33 ms per step at the measured rate, so ~3.3 ms per inference *(estimate)*. That would take libero to ~27 ms.
  - Before anything is built, the next plan must show it's lossless: same ops and dtypes, parity rule §7.3.
  - It keeps every feature: any `num_steps` still works, and each one gets its own table.
  - The user decides whether this becomes the next plan.
- [ ] **Step 3: Update the primer, spec and study notes** as listed under Files.
- [ ] **Step 4: Check links and numbers.** Every number in the new text matches `results/phase3/tpu-v5-lite-pi05_libero-e3-step-breakdown.json`. Run `grep -rn "0.62 GB" docs/ --include=*.md | grep -v plans/` and confirm each remaining hit has a correction note next to it or is a historical record (the Phase 1 and Phase 2 write-ups).
- [ ] **Step 5: Commit**

```bash
git add docs/phase3-results.md docs/primer.md docs/study-notes.md docs/superpowers/specs/2026-12-04-pi05-tpu-inference-engine-design.md
git commit -m "docs: denoising step breakdown; correct the per-step byte budget (adaRMS kernels add 0.23 GB)"
```

**Study:** the new results section, then primer §2.5. *Check yourself:* why is "the step reads its weights slowly" the wrong diagnosis, and what would have caught it earlier? (Answer: comparing measured bytes, not just time, with the budget.)

## Not in this plan

- **Any engine change**, including the adaRMS precompute. That's the next plan, if the user approves it.
- **A new Colab trace.** The E3 trace has everything this needs.
- **`pi05_droid`.** It has the same expert, and only its KV cache differs (+0.6 MB per step at prefix 576), so it isn't worth a session.
