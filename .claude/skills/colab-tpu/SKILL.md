---
name: colab-tpu
description: Use when preparing work to run on a Google Colab TPU (or later a TRC Cloud TPU VM) in this project — writing setup scripts, runbook cells, or bringing results back. Claude cannot reach Colab; the user runs the cells.
---

# Running on Colab TPU

Claude can't open or control Colab. Claude's job is to make the user's run copy-paste simple, safe to
re-run after a disconnect, and to produce results in the same format as local runs.

## Facts to work from

- The free-tier TPU type isn't guaranteed. It's reportedly a **v5e-1** (1 chip, 16 GB HBM, 128 MiB VMEM),
  but availability varies. The first cell always prints `jax.devices()`, and the device kind goes into every result.
- Sessions disconnect and the disk is wiped. Anything worth keeping goes to Google Drive (`drive.mount`)
  at the end of each step, not only at the end of the session.
- openpi pins `jax[cuda12]==0.5.3`. On TPU, replace it with `jax[tpu]==0.5.3` inside openpi's uv env, remove
  `jax-cuda12-*` packages, and set `JAX_PLATFORMS=tpu`. Engine and lab environments use their own (newer)
  JAX with the `[tpu]` extra.
- TPU-only Pallas features (VMEM scratch, `pltpu`, `dimension_semantics`) should already pass in
  `interpret=True` locally before the Colab run (see the `pallas-kernel` skill).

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
