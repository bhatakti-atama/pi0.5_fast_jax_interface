---
name: colab-tpu
description: Use when preparing work to run on a Google Colab TPU (or later a TRC Cloud TPU VM) in this project — writing setup scripts, runbook cells, or bringing results back. Claude cannot reach Colab; the user runs the cells.
---

# Running on Colab TPU

Claude can't open or control Colab. Claude's job is to make the user's run copy-paste simple, safe to
re-run after a disconnect, and to produce results in the same format as local runs.

## Facts to work from

- The TPU type isn't guaranteed. Phase 1 ran on a **v5e-1** (1 chip, 16 GB HBM, 128 MiB VMEM; device kind
  `TPU v5 lite`); the user's plan also offers v6e-1. Getting a machine can take minutes. The first cell always
  prints `jax.devices()`, and the device kind goes into every result.
- Sessions disconnect and the disk is wiped. Anything worth keeping goes to Google Drive (`drive.mount`)
  at the end of each step, not only at the end of the session.
- openpi pins `jax[cuda12]==0.5.3`. On TPU, replace it with `jax[tpu]==0.5.3` inside openpi's uv env, remove
  `jax-cuda12-*` packages, and set `JAX_PLATFORMS=tpu`. Engine and lab environments use their own (newer)
  JAX with the `[tpu]` extra.
- Learned in Phase 1 (all handled in the repo now; keep them handled in new scripts):
  - Colab configures uv to target its system Python (`/usr`, 3.13). Always pass `--python <venv>/bin/python`
    to `uv pip` and `--project` to `uv run`, and set `UV_NO_SYNC=1` so openpi's lockfile doesn't reinstall CUDA JAX.
  - Colab's `gsutil` lacks compiled `crcmod` and refuses large multi-part GCS objects. Download through
    anonymous gcsfs (`reference/openpi_runner.py` does this for openpi's checkpoints).
  - TPU profiler traces use the TPU's own clock, offset from the host's. Time inferences by the device's
    "XLA Modules" events (`reference/trace_summary.py`).
  - Tarballs from `reference/colab/pack.sh` carry the commit in `reference/COMMIT`, so results record it.
- TPU-only Pallas features (VMEM scratch, `pltpu`, `dimension_semantics`) should already pass in
  `interpret=True` locally before the Colab run (see the `pallas-kernel` skill), and every config to be
  run should already lower for TPU locally (`cd lab && uv run python -m tools.precheck_tpu`, CPU only).
  Only VMEM limits and timing are left for Colab.
- Interpret mode on Colab needs the CPU visible: `JAX_PLATFORMS=tpu,cpu` (tpu first stays the default).

## How to write the runbook

- Scripts live in the repo (e.g. `reference/colab/setup_tpu.sh`). Notebook cells only call scripts and pass
  arguments, so there's no logic in cells.
- Every setup step is **idempotent**: it checks whether it's already done and skips it.
- Number the cells and give each an "expected output" line, so the user can tell success from failure without
  reading the code.
- Include a "disconnected?" section: which cells to re-run, then where to resume.
- Getting code in: clone from the project's git remote if one exists; otherwise upload a tarball made by a
  documented local command. Never put credentials or tokens in cells or the repo.
- Getting results out: copy `results/` to Drive, and tell the user the local command to copy them back
  into the repo.
- Benchmarks follow the `benchmark` skill. On TPU, also record `LIBTPU_INIT_ARGS`.

## After the user reports back

Check the returned JSON metadata (device kind, versions, commit) before using numbers. If the TPU type
differs from what the plan assumed, update the expected numbers (primer §2.4 table) before comparing.
