#!/usr/bin/env bash
# Trace E0 on a TPU (before E1): does JAX 0.12.1 still spend ~22% of device time slicing stacked
# weights (B8), as openpi did on JAX 0.5.3? Traces num_steps=10 and num_steps=1 for one config.
# Copies results/phase3/ (summary JSON + raw traces, ~20 MB) to Drive when done.
# Run from the project root:
#   bash engine/colab/trace_engine_tpu.sh /content/drive/MyDrive/pi05_engine/results [config]
set -euo pipefail

DRIVE_RESULTS=${1:?usage: trace_engine_tpu.sh <drive results dir> [config]}
CONFIG=${2:-pi05_libero}
PY="$PWD/engine/.venv/bin/python"   # called directly, never `uv run` (which would sync the CPU lockfile)
export JAX_PLATFORMS=tpu

fx="results/fixtures/$CONFIG/tpu"
if [ ! -f "$fx/meta.json" ]; then
  if [ -f "$DRIVE_RESULTS/fixtures/$CONFIG/tpu/meta.json" ]; then
    mkdir -p "results/fixtures/$CONFIG" && cp -r "$DRIVE_RESULTS/fixtures/$CONFIG/tpu" "$fx"
  else
    echo "ERROR: openpi's TPU fixtures for $CONFIG are neither in $fx nor in $DRIVE_RESULTS/fixtures/$CONFIG/tpu."
    exit 1
  fi
fi

echo "== $CONFIG: trace E0 (first run downloads the checkpoint, ~12 GB)"
(cd engine && "$PY" -m bench.trace_engine --config "$CONFIG" --fixtures "../$fx" --label e0-trace-summary --variant e0)
mkdir -p "$DRIVE_RESULTS/phase3"
cp -r results/phase3/. "$DRIVE_RESULTS/phase3/"
echo "   (results copied to $DRIVE_RESULTS/phase3)"
echo "done"
