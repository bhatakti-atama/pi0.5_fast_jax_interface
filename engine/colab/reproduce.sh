#!/usr/bin/env bash
# Reproduce the headline results on a Colab TPU from a GitHub clone: installs the engine, runs the TPU
# tests, then for each config a sweep of every lossless step (E0, E2, E3, E9, then E0 again for the
# session's run-to-run noise), each checked for parity against openpi's committed answers, and finally
# prints your numbers next to the committed ones.
# Run from the repo root:  bash engine/colab/reproduce.sh [config ...]    (default: pi05_libero)
# Time on a v5e-1: ~15 min for the install, then ~10-15 min per config (the first run downloads the
# ~12 GB openpi checkpoint for that config).
set -euo pipefail
if [ $# -eq 0 ]; then set -- pi05_libero; fi

bash engine/colab/setup_engine_tpu.sh
PY="$PWD/engine/.venv/bin/python"   # called directly, never `uv run` (which would sync the CPU lockfile)
export JAX_PLATFORMS=tpu

echo "== TPU tests"
(cd engine && "$PY" -m pytest -m tpu -q) || echo "   TPU TESTS FAILED: continuing; the sweep below still checks parity."

for config in "$@"; do
  echo "== $config: sweep E0, E2, E3, E9, E0 (parity + timing)"
  (cd engine && "$PY" -m bench.sweep --config "$config" --fixtures "../results/fixtures/$config/tpu" \
      --floor "../results/phase1/noise-floor-$config-cpu-vs-tpu.json" --label reproduce-sweep \
      --variants e0 e2 e3 e9 e0) \
    || echo "   A VARIANT FAILED PARITY for $config (or the sweep failed): see the lines above."
done

echo "== your run vs the committed numbers"
(cd engine && "$PY" -m tools.compare_run)
