#!/usr/bin/env bash
# Reproduce Phase 3 / E0 on a TPU in one command: TPU tests, then for each config the
# parity check (engine vs openpi's TPU fixtures) and the benchmark.
# Copies results/phase3/ to Drive after every step, so a disconnect loses at most one step.
# Run from the project root:
#   bash engine/colab/run_engine_tpu.sh /content/drive/MyDrive/pi05_engine/results [config ...]
set -euo pipefail

DRIVE_RESULTS=${1:?usage: run_engine_tpu.sh <drive results dir> [config ...]}
shift
if [ $# -eq 0 ]; then set -- pi05_libero pi05_droid; fi
CONFIGS=("$@")
PY="$PWD/engine/.venv/bin/python"   # called directly, never `uv run` (which would sync the CPU lockfile)
export JAX_PLATFORMS=tpu

save() {
  mkdir -p "$DRIVE_RESULTS/phase3"
  cp -r results/phase3/. "$DRIVE_RESULTS/phase3/" 2>/dev/null || true
  echo "   (results copied to $DRIVE_RESULTS/phase3)"
}

mkdir -p results/phase3
echo "== TPU tests"
(cd engine && "$PY" -m pytest -m tpu -v) 2>&1 | tee results/phase3/tpu-tests.log \
  || echo "   TPU TESTS FAILED: continuing; send Claude results/phase3/tpu-tests.log"
save

for config in "${CONFIGS[@]}"; do
  fx="results/fixtures/$config/tpu"
  if [ ! -f "$fx/meta.json" ]; then
    if [ -f "$DRIVE_RESULTS/fixtures/$config/tpu/meta.json" ]; then
      mkdir -p "results/fixtures/$config" && cp -r "$DRIVE_RESULTS/fixtures/$config/tpu" "$fx"
    else
      echo "ERROR: openpi's TPU fixtures for $config are neither in $fx nor in $DRIVE_RESULTS/fixtures/$config/tpu."
      echo "       Upload your local results/fixtures/$config/tpu/ folder to that Drive path and re-run."
      exit 1
    fi
  fi
  floor="results/phase1/noise-floor-$config-cpu-vs-tpu.json"

  echo "== $config: parity (engine vs openpi on this TPU; first run downloads the checkpoint, ~12 GB)"
  (cd engine && "$PY" -m bench.parity --config "$config" --fixtures "../$fx" --floor "../$floor" --label e0-tpu --variant e0) \
    || echo "   PARITY FAILED for $config: the benchmark still runs, but E0 isn't signed off. Send Claude the output."
  save

  echo "== $config: benchmark"
  (cd engine && "$PY" -m bench.bench_engine --config "$config" --fixtures "../$fx" --label e0 --variant e0) \
    || echo "   BENCHMARK FAILED for $config: continuing with the next config. Send Claude the output."
  save
done
echo "done"
