#!/usr/bin/env bash
# Set up the Phase 3 engine environment (JAX 0.12.1, TPU build) on a Colab TPU runtime.
# Safe to re-run after a disconnect: each step skips itself if already done.
# Run from the project root:  bash engine/colab/setup_engine_tpu.sh
set -euo pipefail

JAX_VERSION=0.12.1   # same as engine/pyproject.toml
# Same versions as engine/uv.lock (local runs), so the TPU run reads checkpoints with the same orbax.
# Update with: (cd engine && uv export --no-hashes --no-dev | grep -E "^(numpy|orbax|sentencepiece|pillow|gcsfs|pytest)==")
DEPS="numpy==2.5.5 orbax-checkpoint==0.12.13 sentencepiece==0.2.3 pillow==13.0.0 gcsfs==2026.10.1 pytest==9.2.0"
VENV=engine/.venv
export PATH="$HOME/.local/bin:$PATH"

echo "== 1/3 uv"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

echo "== 2/3 engine venv"
if [ ! -x "$VENV/bin/python" ]; then
  uv venv --python 3.12 "$VENV"
fi

echo "== 3/3 JAX $JAX_VERSION (TPU build) + engine dependencies"
# --python pins installs to the engine venv: Colab points uv at its system Python by default.
# Installed directly instead of `uv sync`, because the lockfile pins the CPU build of jax.
if ! "$VENV/bin/python" -c "import jax, sys; sys.exit(jax.__version__ != '$JAX_VERSION')" 2>/dev/null \
   || ! uv pip list --python "$VENV/bin/python" 2>/dev/null | grep -q '^libtpu' \
   || ! "$VENV/bin/python" -c "import orbax.checkpoint as o, sys; sys.exit(o.__version__ != '0.12.13')" 2>/dev/null; then
  # shellcheck disable=SC2086  # DEPS is a space-separated list on purpose
  uv pip install --python "$VENV/bin/python" "jax[tpu]==$JAX_VERSION" $DEPS
fi

JAX_PLATFORMS=tpu "$VENV/bin/python" -c "import jax; print('JAX', jax.__version__, 'devices:', jax.devices())"
