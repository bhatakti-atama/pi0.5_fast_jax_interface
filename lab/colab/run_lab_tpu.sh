#!/usr/bin/env bash
# Run the Phase 2 lab on a Colab TPU: tests (real Mosaic compiles), then both benchmarks.
# Copies results/phase2/ to Drive after every step, so a disconnect loses at most one step.
# Run from the project root:  bash lab/colab/run_lab_tpu.sh /content/drive/MyDrive/pi05_engine/results
set -euo pipefail

DRIVE_RESULTS=${1:?usage: run_lab_tpu.sh <drive results dir>}
PY="$PWD/lab/.venv/bin/python"   # called directly, never `uv run` (which would sync the CUDA lockfile)
# tpu first = the default device. cpu must also be listed: Pallas TPU interpret mode
# simulates the kernel through CPU callbacks and fails with "failed to find a local CPU
# device" if JAX can't see the CPU.
export JAX_PLATFORMS=tpu,cpu

save() {
  mkdir -p "$DRIVE_RESULTS/phase2"
  cp -r results/phase2/. "$DRIVE_RESULTS/phase2/" 2>/dev/null || true
  echo "   (results copied to $DRIVE_RESULTS/phase2)"
}

cd lab
echo "== 1/3 tests (interpret + real TPU)"
"$PY" -m pytest -v 2>&1 | tee ../results/phase2-tpu-tests.log || true
mkdir -p ../results/phase2 && mv ../results/phase2-tpu-tests.log ../results/phase2/tpu-tests.log
cd .. && save && cd lab

echo "== 2/3 Lab 1 benchmark (elementwise)"
"$PY" -m lab1_elementwise.bench --label sweep
cd .. && save && cd lab

echo "== 3/3 Lab 2 benchmark (matmul)"
"$PY" -m lab2_matmul.bench --label sweep
cd .. && save
echo "done"
