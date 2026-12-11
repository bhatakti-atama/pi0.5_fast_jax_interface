#!/usr/bin/env bash
# Phase 3 / E9 on a TPU in one command: TPU tests; then per config the variant sweep (E3, E9, E3
# again), E9's parity, E9's benchmark (warmup of every prompt bucket, then timing, then a per-bucket
# table) with a cold compilation cache and again with a warm one; then a trace of E9 on pi05_libero.
# Copies results/phase3/ to Drive after every step, so a disconnect loses at most one step.
# Run from the project root:
#   bash engine/colab/run_e9_tpu.sh /content/drive/MyDrive/pi05_engine/results [config ...]
set -euo pipefail

DRIVE_RESULTS=${1:?usage: run_e9_tpu.sh <drive results dir> [config ...]}
shift
if [ $# -eq 0 ]; then set -- pi05_libero pi05_droid; fi
CONFIGS=("$@")
PY="$PWD/engine/.venv/bin/python"   # called directly, never `uv run` (which would sync the CPU lockfile)
CACHE=/root/.cache/pi05_engine/jax_cache   # local disk: fast, and wiped with the VM (cold on a fresh one)
export JAX_PLATFORMS=tpu
# Start with an empty cache, so each config's first E9 benchmark really is cold, even when this
# script is re-run on a VM that survived a browser disconnect (each config runs cold before warm).
rm -rf "$CACHE"

save() {
  mkdir -p "$DRIVE_RESULTS/phase3"
  cp -r results/phase3/. "$DRIVE_RESULTS/phase3/" 2>/dev/null || true
  echo "   (results copied to $DRIVE_RESULTS/phase3)"
}

fixtures_for() {  # copies openpi's TPU fixtures from Drive if they aren't here yet
  local fx="results/fixtures/$1/tpu"
  if [ ! -f "$fx/meta.json" ]; then
    if [ -f "$DRIVE_RESULTS/fixtures/$1/tpu/meta.json" ]; then
      # rm first: after an interrupted copy, cp -r would nest a second tpu/ inside the partial one.
      rm -rf "$fx" && mkdir -p "results/fixtures/$1" && cp -r "$DRIVE_RESULTS/fixtures/$1/tpu" "$fx"
    else
      echo "ERROR: openpi's TPU fixtures for $1 are neither in $fx nor in $DRIVE_RESULTS/fixtures/$1/tpu."
      echo "       Upload your local results/fixtures/$1/tpu/ folder to that Drive path and re-run."
      exit 1
    fi
  fi
}

mkdir -p results/phase3
echo "== TPU tests"
(cd engine && "$PY" -m pytest -m tpu -v) 2>&1 | tee results/phase3/tpu-tests-e9.log \
  || echo "   TPU TESTS FAILED: continuing; send Claude results/phase3/tpu-tests-e9.log"
save

for config in "${CONFIGS[@]}"; do
  fixtures_for "$config"
  fx="../results/fixtures/$config/tpu"
  floor="../results/phase1/noise-floor-$config-cpu-vs-tpu.json"

  echo "== $config: variant sweep (first run downloads the checkpoint, ~12 GB)"
  (cd engine && "$PY" -m bench.sweep --config "$config" --fixtures "$fx" --floor "$floor" --label e9-sweep \
      --variants e3 e9 e3) \
    || echo "   SWEEP FAILED OR A VARIANT FAILED PARITY for $config: continuing. Send Claude the output."
  save

  echo "== $config: E9 parity"
  (cd engine && "$PY" -m bench.parity --config "$config" --variant e9 --fixtures "$fx" --floor "$floor" --label e9-tpu) \
    || echo "   PARITY FAILED for $config: E9 isn't signed off. Send Claude the output."
  save

  echo "== $config: E9 benchmark (compilation cache cold for this config)"
  (cd engine && "$PY" -m bench.bench_engine --config "$config" --variant e9 --fixtures "$fx" --label e9 \
      --compile-cache "$CACHE") \
    || echo "   BENCHMARK FAILED for $config: continuing. Send Claude the output."
  save

  echo "== $config: E9 benchmark again (new process, cache warm)"
  (cd engine && "$PY" -m bench.bench_engine --config "$config" --variant e9 --fixtures "$fx" --label e9-warmcache \
      --compile-cache "$CACHE") \
    || echo "   BENCHMARK FAILED for $config: continuing. Send Claude the output."
  save
done

echo "== pi05_libero: trace E9"
fixtures_for pi05_libero
(cd engine && "$PY" -m bench.trace_engine --config pi05_libero --variant e9 \
    --fixtures ../results/fixtures/pi05_libero/tpu --label e9-trace-summary) \
  || echo "   TRACE FAILED: send Claude the output."
save
echo "done"
