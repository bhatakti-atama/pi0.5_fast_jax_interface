# Colab TPU runbook

> **Just want to reproduce the results?** Use [colab/reproduce.ipynb](../colab/reproduce.ipynb). It clones the
> repo from GitHub, runs E0 → E2 → E3 → E9 with parity checks, and compares your numbers with the committed
> ones. It needs no Drive and no openpi install. The sections below are the project's own working runbook,
> one per phase. They use a tarball uploaded to Google Drive.

Seven parts: [Phase 1](#phase-1--stock-openpi-baseline) (stock openpi baseline),
[Phase 2](#phase-2--pallas-lab) (the Pallas lab kernels), [Phase 3 / E0](#phase-3--e0-parity-engine)
(our engine), [Phase 3 / E0 trace](#phase-3--e0-trace-before-e1) (a profile of E0 before E1),
[Phase 3 / E2](#phase-3--e2-skip-config-absent-slots) (skip config-absent camera slots),
[Phase 3 / E3](#phase-3--e3-prompt-length-buckets) (prompt length buckets) and
[Phase 3 / E9](#phase-3--e9-precomputed-adarms-modulation) (precomputed adaRMS modulation). All use the
same tarball and Drive folder.

# Phase 1 — stock openpi baseline

Runs the same Phase 1 measurements on a Colab TPU: fixtures, benchmarks, a trace.
You run the cells; each one lists what success looks like. Plan for about 1–1.5 hours, most of it
downloading two 12 GB checkpoints.

## Before you start (on your desktop)

```bash
cd ~/projects/pi0.5_fast_jax_interface
bash reference/colab/pack.sh
```
Upload the resulting `pi05-engine.tar.gz` to Google Drive in a folder named `pi05_engine`
(so the path is `MyDrive/pi05_engine/pi05-engine.tar.gz`).

## Cells

Open a new Colab notebook. **Runtime → Change runtime type → v5e-1 TPU** (the design target; v6e-1 also
works but uses compute units faster), then run in order. Getting a TPU machine can take a few minutes:
the first cell waits until the top-right corner shows the runtime is connected.

**Cell 1: which TPU did we get?**
```python
!python -c "import jax; print(jax.devices())" 2>/dev/null || echo "no jax yet (fine)"
!ls /dev/accel* /dev/vfio 2>/dev/null; nproc; free -g | head -2
```
Expected: TPU device files are listed. Write down the TPU type Colab shows (e.g. "v5e-1").

**Cell 2: Drive + project code**
```python
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/pi05 && tar -xzf /content/drive/MyDrive/pi05_engine/pi05-engine.tar.gz -C /content/pi05
%cd /content/pi05
!ls
```
Expected: `README.md  docs  reference ...`

**Cell 3: environment for every later cell**
```python
%env UV_NO_SYNC=1
%env JAX_PLATFORMS=tpu
%env EXPECT_PLATFORM=tpu
import os
os.environ["PATH"] = "/root/.local/bin:" + os.environ["PATH"]  # where uv installs itself; keeps Colab's own PATH
```
`UV_NO_SYNC=1` matters: without it, `uv run` re-installs the CUDA build of JAX and the TPU disappears.

**Cell 4: install (10–20 min)**
```python
!bash reference/colab/setup_tpu.sh
```
Expected last line: `JAX 0.5.3 devices: [TpuDevice(id=0, ...)]`

**Cell 5: environment test**
```python
!uv run --no-sync --project third_party/openpi pytest reference/tests/test_env.py -v
```
Expected: `3 passed`

**Cell 6: fixtures (downloads checkpoints + LIBERO episodes)**
```python
!uv run --no-sync --project third_party/openpi python reference/make_fixtures.py --config pi05_libero --device-label tpu
!uv run --no-sync --project third_party/openpi python reference/make_fixtures.py --config pi05_droid --device-label tpu
!mkdir -p /content/drive/MyDrive/pi05_engine/results && cp -r results/* /content/drive/MyDrive/pi05_engine/results/
```
Expected: `wrote 32 fixtures to results/fixtures/pi05_libero/tpu` (and `pi05_droid/tpu`).
Same LIBERO frames and same noise as the GPU run, so the comparison is fair.

**Cell 7: benchmarks (keep nothing else running)**
```python
!uv run --no-sync --project third_party/openpi python reference/bench_openpi.py --config pi05_libero --fixtures results/fixtures/pi05_libero/tpu
!uv run --no-sync --project third_party/openpi python reference/bench_openpi.py --config pi05_droid --fixtures results/fixtures/pi05_droid/tpu
!cp -r results/* /content/drive/MyDrive/pi05_engine/results/
```
Expected: printed p50/p99 lines and `wrote results/phase1/tpu-...-baseline.json` for both.

**Cell 8: trace**
```python
!uv run --no-sync --project third_party/openpi python reference/trace_openpi.py --config pi05_libero --fixtures results/fixtures/pi05_libero/tpu --out results/phase1/traces/tpu-pi05_libero
!uv run --no-sync --project third_party/openpi python reference/trace_summary.py results/phase1/traces/tpu-pi05_libero/plugins/profile/*/perfetto_trace.json.gz --json-out results/phase1/tpu-pi05_libero-trace-summary.json
!cp -r results/* /content/drive/MyDrive/pi05_engine/results/
```
Expected: a busy/idle line and a top-kernels table.

## Disconnected?

Re-run cells 2, 3 and 4 (cell 4 skips finished steps; checkpoints already downloaded this session
may need downloading again if the runtime was reset). Then continue from the first cell whose
results aren't in `MyDrive/pi05_engine/results/` yet.

## Bringing results home

Download `MyDrive/pi05_engine/results/` and merge it into the project's `results/` folder
(fixtures go to `results/fixtures/*/tpu/`, JSON to `results/phase1/`, traces to `results/phase1/traces/`).
Then ask Claude to run Task 10's GPU-vs-TPU comparison and finish the write-up.

## If something fails

- `jax.devices()` shows CPU, not TPU: check cell 3 ran, then re-run cell 4.
- Out of memory on TPU: note the TPU type (from cell 1). π0.5 needs ~6.6 GB, so anything with ≥ 16 GB HBM should fit.
- No TPU runtime available: try later, or wait for TRC. Phase 1's 3080 results stand on their own.
- `CommandException: Downloading this composite object requires integrity checking with CRC32c`: the
  tarball predates the download fix (commit f11475d). Re-run `pack.sh`, upload again, and
  delete `~/.cache/openpi/openpi-assets/checkpoints/*.partial` and `*.lock` before retrying.
- `Failed to build labmaze` with `Using Python 3.13 environment at: /usr` in cell 4: the tarball predates
  the setup-script fix. Re-running cell 4 works (step 3 is skipped once openpi's environment exists).
- Trace summary says `busy 0.0 ms, kernels/call 0`: the tarball predates TPU trace support. The trace
  itself is fine; summarize it on the desktop after bringing results home.

# Phase 2 — Pallas lab

Runs the lab's tests with real TPU compiles (until now the TPU kernels were only simulated in
interpret mode), then the Lab 1 and Lab 2 benchmarks with block sweeps. No checkpoints to download,
so it's much quicker than Phase 1: plan for about 20–30 minutes.

## Before you start (on your desktop)

```bash
cd ~/projects/pi0.5_fast_jax_interface
(cd lab && uv run pytest -q && uv run python -m tools.precheck_tpu)   # all local checks, CPU only
bash reference/colab/pack.sh
```
The checks should end with `... passed` and `N/N TPU sweep configs lower for TPU`. Fix anything they
report before spending TPU time. Then upload `pi05-engine.tar.gz` to `MyDrive/pi05_engine/`, replacing
the old one.

## Cells

New notebook, **Runtime → Change runtime type → v5e-1 TPU**.

**Cell 1: which TPU did we get?**
```python
!ls /dev/accel* /dev/vfio 2>/dev/null; nproc
```
Expected: TPU device files listed. Write down the TPU type Colab shows.

**Cell 2: Drive + project code**
```python
from google.colab import drive
drive.mount('/content/drive')
!rm -rf /content/pi05 && mkdir -p /content/pi05 && tar -xzf /content/drive/MyDrive/pi05_engine/pi05-engine.tar.gz -C /content/pi05
%cd /content/pi05
!ls lab
```
Expected: `colab  common  conftest.py  lab1_elementwise  lab2_matmul  pyproject.toml ...`

**Cell 3: lab environment (2–5 min)**
```python
import os
os.environ["PATH"] = "/root/.local/bin:" + os.environ["PATH"]
!bash lab/colab/setup_lab_tpu.sh
```
Expected last line: `JAX 0.12.1 devices: [TpuDevice(id=0, ...)]`

**Cell 4: tests + benchmarks (15–25 min, keep nothing else running)**
```python
!bash lab/colab/run_lab_tpu.sh /content/drive/MyDrive/pi05_engine/results
```
Expected, in order:
- `== 1/3 tests`: ends with `N passed` (no `gpu` tests run here; they're skipped). If any `tpu` test
  fails, the script carries on: the benchmarks record failing block sizes as failures, and the test
  log is saved as `results/phase2/tpu-tests.log`.
- `== 2/3 Lab 1`: a table of block sizes with GB/s and % of peak bandwidth, then `wrote results/phase2/tpu-v5-lite-lab1-gelu-sweep.json`.
- `== 3/3 Lab 2`: tables for `prefix_mlp` and `suffix_mlp`, then `wrote results/phase2/tpu-v5-lite-lab2-matmul-sweep.json`.

**Cell 5: fixed per-call cost and streaming bandwidth probe (1–2 min)**
```python
!cd lab && JAX_PLATFORMS=tpu .venv/bin/python -m probes.tpu_overhead 2>&1 | grep -v -i warn
!cp -r results/phase2/. /content/drive/MyDrive/pi05_engine/results/phase2/
```
Expected: five timing lines, then `estimate: extra bytes stream at ... GB/s; fixed cost per call ... ms`
and `wrote results/phase2/tpu-v5-lite-overhead-probe-probe.json`. (Phase 2's estimate, from an interactive
run: ~700 GB/s and ~0.19 ms.)

## Disconnected?

Re-run cells 2 and 3 (cell 3 skips finished steps), then cell 4. Results from finished steps are
already in `MyDrive/pi05_engine/results/phase2/`.

## Bringing results home

Download `MyDrive/pi05_engine/results/phase2/` into the project's `results/phase2/`, then ask Claude
to finish Phase 2 (Task 7: TPU notes and write-up). If Colab gave you something other than a v5e,
that's fine: results record the device, and v6e has peak numbers built in (other types save timings
without % of peak).

## If something fails (Phase 2)

- `JAX 0.12.1 devices: [CpuDevice...]`: the TPU build didn't install. Re-run cell 3 and send Claude its output.
- Many sweep lines say `failed: ... VMEM` or `... block shape`: expected for some block sizes (that's what
  the sweep is for). Only a problem if *every* config of a shape fails.
- A line says `wrong:`: a block size returned incorrect numbers. It's excluded from the results. Tell Claude,
  since on TPU that points at a kernel bug, not hardware.

# Phase 3 / E0 — parity engine

Checks our engine against openpi on the TPU (parity), then benchmarks it with the Phase 1 protocol, for
`pi05_libero` and `pi05_droid`. One script does all of it. Plan for about 30–45 minutes, most of it
downloading the two checkpoints (~12 GB each) and compiling.

## Before you start (on your desktop)

```bash
cd ~/projects/pi0.5_fast_jax_interface
(cd engine && uv run pytest -q -m "not checkpoint" && uv run python -m tools.precheck_tpu)   # CPU only
bash reference/colab/pack.sh
```
The checks should end with `... passed` and four `OK  pi05_... num_steps=...` lines. Upload
`pi05-engine.tar.gz` to `MyDrive/pi05_engine/`, replacing the old one. Phase 1's TPU fixtures should
already be in `MyDrive/pi05_engine/results/fixtures/<config>/tpu/`. If they aren't, upload your local
`results/fixtures/pi05_libero/tpu` and `results/fixtures/pi05_droid/tpu` folders there.

## Cells

New notebook, **Runtime → Change runtime type → v5e-1 TPU** (a v6e works too; results record the device).

**Cell 1: Drive + project code**
```python
from google.colab import drive
drive.mount('/content/drive')
!rm -rf /content/pi05 && mkdir -p /content/pi05 && tar -xzf /content/drive/MyDrive/pi05_engine/pi05-engine.tar.gz -C /content/pi05
%cd /content/pi05
!ls engine
```
Expected: `bench  colab  conftest.py  models  pyproject.toml  pytest.ini  tests  tools ...`

**Cell 2: engine environment (2–5 min)**
```python
import os
os.environ["PATH"] = "/root/.local/bin:" + os.environ["PATH"]
!bash engine/colab/setup_engine_tpu.sh
```
Expected last line: `JAX 0.12.1 devices: [TpuDevice(id=0, ...)]`

**Cell 3: tests, parity, benchmark (30–45 min, keep nothing else running)**
```python
!bash engine/colab/run_engine_tpu.sh /content/drive/MyDrive/pi05_engine/results
```
Expected, in order:
- `== TPU tests`: `2 passed` (everything else is deselected).
- `== pi05_libero: parity`: a download line the first time, `f00 done` … `f31 done`, then
  `PASS: worst max_abs ... (floor ...)` and `wrote ../results/phase3/tpu-v5-lite-pi05_libero-parity-e0-tpu.json`.
  `FAIL` means E0 doesn't match openpi on the TPU. The script carries on, but tell Claude.
- `== pi05_libero: benchmark`: `device p50/p99 (10 steps): ...`, the prefix/per-step split, the end-to-end
  line, then `wrote ../results/phase3/tpu-v5-lite-pi05_libero-e0.json`. For comparison, openpi measured
  52.7 ms p50 here in Phase 1; E0 should land close to that.
- The same two steps for `pi05_droid`, then `done`.

## Disconnected?

Re-run cells 1 and 2 (cell 2 skips finished steps), then cell 3 with only the configs still missing from
`MyDrive/pi05_engine/results/phase3/`, e.g.
`!bash engine/colab/run_engine_tpu.sh /content/drive/MyDrive/pi05_engine/results pi05_droid`.
Checkpoints download again after a runtime reset.

## Bringing results home

Download `MyDrive/pi05_engine/results/phase3/` into the project's `results/phase3/`, then ask Claude to
finish E0 (Task 10: results write-up).

## If something fails (Phase 3)

- `JAX 0.12.1 devices: [CpuDevice...]`: the TPU build didn't install. Re-run cell 2 and send Claude its output.
- `ERROR: openpi's TPU fixtures ... are neither in ...`: upload them as described under "Before you start".
- Out of memory during the benchmark: send Claude the error. The engine holds ~6.2 GB of bf16 weights on a
  16 GB v5e, like openpi did.

# Phase 3 / E0 trace (before E1)

One question before building E1: does JAX 0.12.1 still spend ~22% of device time slicing the stacked
layer weights (`dynamic-slice`, B8), as openpi did on JAX 0.5.3 (11.6 ms per inference)? This run
records profiler traces of E0 on `pi05_libero`, for `num_steps=10` and `num_steps=1`, and summarizes
them. It doesn't check parity or run the benchmark. Plan for about 15–20 minutes, most of it downloading
the checkpoint.

## Before you start (on your desktop)

```bash
cd ~/projects/pi0.5_fast_jax_interface
(cd engine && uv run pytest -q -m "not checkpoint")   # CPU only
bash reference/colab/pack.sh
```
Upload `pi05-engine.tar.gz` to `MyDrive/pi05_engine/`, replacing the old one. The TPU fixtures from
Phase 1 are already in `MyDrive/pi05_engine/results/fixtures/pi05_libero/tpu/`.

## Cells

New notebook, **Runtime → Change runtime type → v5e-1 TPU**. Use a v5e: the comparison is with Phase 1's v5e trace.

**Cells 1 and 2:** the same as [Phase 3 / E0](#phase-3--e0-parity-engine) (Drive + code, then the engine environment).

**Cell 3: trace (10–15 min)**
```python
!bash engine/colab/trace_engine_tpu.sh /content/drive/MyDrive/pi05_engine/results
```
Expected: a download line the first time, then a `10 steps: wall ... busy ... idle ...` line (wall should
be about 43 ms), a list of the top kernel families, then
`dynamic-slice: X ms/inference (Y%); prefix ~... ms, per step ~... ms (openpi on JAX 0.5.3: 11.63 ms, 22.5%)`,
`wrote ../results/phase3/tpu-v5-lite-pi05_libero-e0-trace-summary.json`, and `done`.

## Disconnected?

Re-run cells 1, 2 and 3. Cell 3 downloads the checkpoint again after a runtime reset.

## Bringing results home

Download `MyDrive/pi05_engine/results/phase3/tpu-v5-lite-pi05_libero-e0-trace-summary.json` into the
project's `results/phase3/`. The raw traces (`results/phase3/traces/`) are optional and not committed; get
them if you want to look at the timeline in https://ui.perfetto.dev. Then send Claude the
`dynamic-slice:` line, or just say the file is in place.

# Phase 3 / E2 — skip config-absent slots

Measures E2 against E0 in one session: a sweep runs E0, each change alone (`skip_absent`,
`siglip_batched`), E2, then E0 again, with parity and timing for each. Then E2's own parity, its
benchmark with a cold and then a warm compilation cache, and a trace. Both configs. Plan for about
60–75 minutes: two checkpoint downloads, and each config's checkpoint is loaded 4 times (sweep,
parity, two benchmarks).

## Before you start (on your desktop)

```bash
cd ~/projects/pi0.5_fast_jax_interface
(cd engine && uv run pytest -q -m "not checkpoint" && uv run python -m tools.precheck_tpu)   # CPU only
bash reference/colab/pack.sh
```
The checks should end with `... passed` and eight `OK  pi05_... e0|e2 num_steps=...` lines. Upload
`pi05-engine.tar.gz` to `MyDrive/pi05_engine/`, replacing the old one. The TPU fixtures from Phase 1 are
already in `MyDrive/pi05_engine/results/fixtures/<config>/tpu/`.

## Cells

New notebook, **Runtime → Change runtime type → v5e-1 TPU** (E0 was measured on a v5e; another TPU type
still works, but its numbers can't be compared with E0's).

**Cells 1 and 2:** the same as [Phase 3 / E0](#phase-3--e0-parity-engine) (Drive + code, then the engine environment).

**Cell 3: tests, sweep, parity, benchmarks, trace (60–75 min, keep nothing else running)**
```python
!bash engine/colab/run_e2_tpu.sh /content/drive/MyDrive/pi05_engine/results
```
Expected, in order:
- `== TPU tests`: `2 passed`.
- `== pi05_libero: variant sweep`: five lines, `e0`, `skip_absent`, `siglip_batched`, `e2`, `e0_repeat`,
  each `parity PASS (...)  device p50/p99 ...`. Rough expectations: `e0` and `e0_repeat` ~43.2 ms;
  `skip_absent` and `e2` around 35–37 ms; `siglip_batched` within ~1 ms of `e0`. Then
  `E0 run-to-run spread: ...` (under ~0.1 ms) and a `wrote ...-e2-sweep.json` line. A `FAIL` means that
  variant doesn't match openpi; the script carries on, but tell Claude.
- `== pi05_libero: E2 parity`: `f00 done` … `f31 done`, then `PASS: ...`.
- `== pi05_libero: E2 benchmark (compilation cache cold ...)`: the usual benchmark lines.
- `== pi05_libero: E2 benchmark again (... cache warm)`: the same numbers within noise. Only the
  first-call time in the result file should drop.
- The same four steps for `pi05_droid`.
- `== pi05_libero: trace E2`: `10 steps: wall ...` (about E2's p50), the top kernels, the `dynamic-slice:` line, then `done`.

## Disconnected?

Re-run cells 1 and 2, then cell 3 with only the configs whose `...-e2-warmcache.json` isn't in
`MyDrive/pi05_engine/results/phase3/` yet, e.g.
`!bash engine/colab/run_e2_tpu.sh /content/drive/MyDrive/pi05_engine/results pi05_droid`.
The trace runs again at the end; that's fine. Checkpoints download again after a runtime reset.

## Bringing results home

Download the new files from `MyDrive/pi05_engine/results/phase3/` (`*-e2-sweep.json`, `*-parity-e2-tpu.json`,
`*-e2.json`, `*-e2-warmcache.json`, `*-e2-trace-summary.json`, `tpu-tests-e2.log`) into the project's
`results/phase3/`. Then ask Claude to finish E2 (Task 6: results write-up).

## If something fails (Phase 3 / E2)

- A sweep variant or the E2 parity says `FAIL`: send Claude the output. Don't re-run hoping it passes;
  the TPU is deterministic run to run.
- `ValueError: slot 2 (right_wrist_0_rgb) is marked present ...`: the inputs and the config disagree about
  which cameras exist. Send Claude the output.
- Anything from Phase 3 / E0's list above.

# Phase 3 / E3 — prompt length buckets

Measures E3 against E2 in one session: a sweep runs E2, E3, then E2 again, with parity and timing for
each. Then E3's own parity, its benchmark with a cold and then a warm compilation cache, and a trace.
Both configs. Plan for about 50–65 minutes: two checkpoint downloads, and each config's checkpoint is
loaded 4 times (sweep, parity, two benchmarks).

New this time: each E3 benchmark first **warms up** every prompt bucket (32, 64, 128, 200 tokens) at 10
and 1 denoising steps, so 8 programs compile before any timing starts. It then times the fixture's own
bucket, and after that the same request forced into each larger bucket (the per-bucket table).

## Before you start (on your desktop)

```bash
cd ~/projects/pi0.5_fast_jax_interface
(cd engine && uv run pytest -q -m "not checkpoint" && uv run python -m tools.precheck_tpu)   # CPU only
bash reference/colab/pack.sh
```
The checks should end with `... passed` and sixteen `OK  pi05_...` lines (e0 and e2 at 1 and 10 steps,
then `e3 bucket=32|64|128|200 num_steps=10`, for each config). Upload `pi05-engine.tar.gz` to
`MyDrive/pi05_engine/`, replacing the old one. The TPU fixtures from Phase 1 are already in
`MyDrive/pi05_engine/results/fixtures/<config>/tpu/`.

## Cells

New notebook, **Runtime → Change runtime type → v5e-1 TPU** (E2 was measured on a v5e; another TPU type
still works, but its numbers can't be compared with E2's).

**Cells 1 and 2:** the same as [Phase 3 / E0](#phase-3--e0-parity-engine) (Drive + code, then the engine environment).

**Cell 3: tests, sweep, parity, benchmarks, trace (50–65 min, keep nothing else running)**
```python
!bash engine/colab/run_e3_tpu.sh /content/drive/MyDrive/pi05_engine/results
```
Expected, in order:
- `== TPU tests`: `2 passed`.
- `== pi05_libero: variant sweep`: three lines, `e2`, `e3`, `e2_repeat`, each
  `parity PASS (...)  device p50/p99 ...`. Rough expectations: `e2` and `e2_repeat` ~34.2 ms; `e3`
  roughly 30–31 ms. Then `e2 run-to-run spread: ...` (under ~0.1 ms) and a `wrote ...-e3-sweep.json`
  line. A `FAIL` means that variant doesn't match openpi; the script carries on, but tell Claude.
- `== pi05_libero: E3 parity`: `f00 done` … `f31 done`, then `PASS: ...`.
- `== pi05_libero: E3 benchmark (compilation cache cold ...)`: the usual benchmark lines, then
  `warmup (compile every program): ... ms` (tens of seconds), `bucket used: 32 tokens`, and one
  `bucket   32|64|128|200: device p50 ... ms` line per bucket, growing with the bucket.
- `== pi05_libero: E3 benchmark again (... cache warm)`: the same latencies within noise; the
  `warmup` line should be far lower than in the cold run (cache loads instead of compiles).
- The same four steps for `pi05_droid`: `e3` around ~31 ms, `bucket used: 64 tokens`, and the
  per-bucket table starting at 64.
- `== pi05_libero: trace E3`: `10 steps: wall ...` (about E3's p50), the top kernels, the `dynamic-slice:` line, then `done`.

## Disconnected?

Re-run cells 1 and 2, then cell 3 with only the configs whose `...-e3-warmcache.json` isn't in
`MyDrive/pi05_engine/results/phase3/` yet, e.g.
`!bash engine/colab/run_e3_tpu.sh /content/drive/MyDrive/pi05_engine/results pi05_droid`.
The trace runs again at the end; that's fine. Checkpoints download again after a runtime reset.

## Bringing results home

Download the new files from `MyDrive/pi05_engine/results/phase3/` (`*-e3-sweep.json`, `*-parity-e3-tpu.json`,
`*-e3.json`, `*-e3-warmcache.json`, `*-e3-trace-summary.json`, `tpu-tests-e3.log`) into the project's
`results/phase3/`. Then ask Claude to finish E3 (Task 5: results, defaults, sign-off).

## If something fails (Phase 3 / E3)

- A sweep variant or the E3 parity says `FAIL`: send Claude the output. Don't re-run hoping it passes;
  the TPU is deterministic run to run.
- `ValueError: ... would drop real tokens` or `token_mask must be all real tokens first`: a request's
  prompt didn't fit the bucket logic. Send Claude the output.
- Anything from Phase 3 / E2's and E0's lists above.

# Phase 3 / E9 — precomputed adaRMS modulation

Measures E9 against E3 in one session: a sweep runs E3, E9, then E3 again, with parity and timing for
each. Then E9's own parity, its benchmark with a cold and then a warm compilation cache, and a trace.
Both configs. The script has the same shape as E3's, so plan for about 50–65 minutes again.

New this time: before the first request at each step count, the engine builds a small **adaRMS table**
(the modulation for every step, ~0.23 MB per step). The benchmark's warmup builds them, so nothing
changes in what you see; a table takes milliseconds.

## Before you start (on your desktop)

```bash
cd ~/projects/pi0.5_fast_jax_interface
(cd engine && uv run pytest -q -m "not checkpoint" && uv run python -m tools.precheck_tpu)   # CPU only
bash reference/colab/pack.sh
```
The checks should end with `... passed` and 26 `OK  pi05_...` lines: for each config, e0 and e2 at 1
and 10 steps, `e3 bucket=32|64|128|200 num_steps=10`, then `e9 bucket=32|64|128|200 num_steps=10` and
`e9 bucket=200 num_steps=1`. Upload `pi05-engine.tar.gz` to `MyDrive/pi05_engine/`, replacing the old one.
The TPU fixtures are already in `MyDrive/pi05_engine/results/fixtures/<config>/tpu/`.

## Cells

New notebook, **Runtime → Change runtime type → v5e-1 TPU** (E3 was measured on a v5e; another TPU type
still works, but compare only within this session's sweep).

**Cells 1 and 2:** the same as [Phase 3 / E0](#phase-3--e0-parity-engine) (Drive + code, then the engine environment).

**Cell 3: tests, sweep, parity, benchmarks, trace (50–65 min, keep nothing else running)**
```python
!bash engine/colab/run_e9_tpu.sh /content/drive/MyDrive/pi05_engine/results
```
Expected, in order:
- `== TPU tests`: `2 passed`.
- `== pi05_libero: variant sweep`: three lines, `e3`, `e9`, `e3_repeat`, each
  `parity PASS (...)  device p50/p99 ...`. Rough expectations: `e3` and `e3_repeat` ~30.5 ms; `e9`
  ~27 ms *(estimate: −0.36 ms per denoising step)*. Then `e3 run-to-run spread: ...` and a
  `wrote ...-e9-sweep.json` line. A `FAIL` means that variant doesn't match openpi; the script carries
  on, but tell Claude.
- `== pi05_libero: E9 parity`: `f00 done` … `f31 done`, then `PASS: ...`.
- `== pi05_libero: E9 benchmark (compilation cache cold ...)`: as for E3, with lower latencies, the
  `warmup` line, `bucket used: 32 tokens` and the per-bucket table.
- `== pi05_libero: E9 benchmark again (... cache warm)`: the same latencies within noise; a much lower
  `warmup` line.
- The same four steps for `pi05_droid`: `e3` ~31.2 ms, `e9` ~27.6 ms *(estimate)*, `bucket used: 64 tokens`.
- `== pi05_libero: trace E9`: `10 steps: wall ...` should be about 3.6 ms lower than E3's trace, then
  `done`.

## Disconnected?

Re-run cells 1 and 2, then cell 3 with only the configs whose `...-e9-warmcache.json` isn't in
`MyDrive/pi05_engine/results/phase3/` yet, e.g.
`!bash engine/colab/run_e9_tpu.sh /content/drive/MyDrive/pi05_engine/results pi05_droid`.

## Bringing results home

Download the new files from `MyDrive/pi05_engine/results/phase3/` (`*-e9-sweep.json`, `*-parity-e9-tpu.json`,
`*-e9.json`, `*-e9-warmcache.json`, `*-e9-trace-summary.json`, `tpu-tests-e9.log`) into the project's
`results/phase3/`. Also download the trace folder
`results/phase3/traces/*-e9-trace-summary-10step/`: Claude needs it for the step breakdown. Then ask
Claude to finish E9 (Task 5: results write-up).

## If something fails (Phase 3 / E9)

- A sweep variant or the E9 parity says `FAIL`: send Claude the output. Don't re-run hoping it passes;
  the TPU is deterministic run to run.
- `ValueError: ... precompute_adarms ...`: an E9 program was called without its table. That's an engine
  bug; send Claude the output.
- Anything from Phase 3 / E3's, E2's and E0's lists above.
