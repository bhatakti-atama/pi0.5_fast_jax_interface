#!/usr/bin/env bash
# Set up the Phase 3 engine environment (JAX 0.12.1, TPU build) on a Colab TPU runtime.
# Safe to re-run after a disconnect: each step skips itself if already done.
# Run from the project root:  bash engine/colab/setup_engine_tpu.sh
set -euo pipefail

JAX_VERSION=0.12.1   # same as engine/pyproject.toml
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
   || ! "$VENV/bin/python" -c "import orbax.checkpoint, sentencepiece, PIL, gcsfs" 2>/dev/null; then
  uv pip install --python "$VENV/bin/python" "jax[tpu]==$JAX_VERSION" numpy orbax-checkpoint sentencepiece pillow gcsfs pytest
fi

JAX_PLATFORMS=tpu "$VENV/bin/python" -c "import jax; print('JAX', jax.__version__, 'devices:', jax.devices())"
