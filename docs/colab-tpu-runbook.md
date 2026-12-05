# Colab TPU runbook (Phase 1, Task 9)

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
  tarball predates the download fix (Phase 1 commit after 77a751f). Re-run `pack.sh`, upload again, and
  delete `~/.cache/openpi/openpi-assets/checkpoints/*.partial` and `*.lock` before retrying.
- `Failed to build labmaze` with `Using Python 3.13 environment at: /usr` in cell 4: the tarball predates
  the setup-script fix. Re-running cell 4 works (step 3 is skipped once openpi's environment exists).
- Trace summary says `busy 0.0 ms, kernels/call 0`: the tarball predates TPU trace support. The trace
  itself is fine; summarize it on the desktop after bringing results home.
