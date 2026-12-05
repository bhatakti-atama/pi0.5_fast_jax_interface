#!/usr/bin/env bash
# Set up stock openpi with the TPU build of JAX on a Colab TPU runtime (or a Cloud TPU VM).
# Safe to re-run after a disconnect: each step skips itself if already done.
# Run from the project root:  bash reference/colab/setup_tpu.sh
set -euo pipefail

OPENPI_COMMIT=215abfb217dbac7d5f1273282331b9b1866c0479
JAX_VERSION=0.5.3   # openpi's pin; keep identical to the GPU baseline
export PATH="$HOME/.local/bin:$PATH"

echo "== 1/4 uv"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

echo "== 2/4 openpi @ $OPENPI_COMMIT"
if [ ! -d third_party/openpi/.git ]; then
  git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi third_party/openpi
fi
git -C third_party/openpi checkout -q "$OPENPI_COMMIT"
git -C third_party/openpi submodule update -q --init --recursive

echo "== 3/4 openpi environment"
if [ ! -x third_party/openpi/.venv/bin/python ]; then
  # --python pins the install to openpi's .venv: Colab configures uv to target its system Python
  # (/usr, Python 3.13) by default, where openpi's simulator dependencies fail to build.
  (cd third_party/openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync \
    && GIT_LFS_SKIP_SMUDGE=1 uv pip install --python .venv/bin/python -e .)
fi

echo "== 4/4 swap CUDA JAX for TPU JAX"
PY=third_party/openpi/.venv/bin/python
# Remove the CUDA plugin packages openpi's lockfile installs; they're useless on TPU.
CUDA_PKGS=$(uv pip list --python "$PY" 2>/dev/null | awk '/^jax-cuda12/ {print $1}')
if [ -n "$CUDA_PKGS" ]; then
  uv pip uninstall --python "$PY" $CUDA_PKGS
fi
if ! uv pip list --python "$PY" 2>/dev/null | grep -q '^libtpu'; then
  uv pip install --python "$PY" "jax[tpu]==$JAX_VERSION" \
    --find-links https://storage.googleapis.com/jax-releases/libtpu_releases.html
fi

# IMPORTANT: from here on, always use `uv run --no-sync` (or UV_NO_SYNC=1), otherwise uv
# re-installs the CUDA build from openpi's lockfile and undoes step 4.
JAX_PLATFORMS=tpu "$PY" -c "import jax; print('JAX', jax.__version__, 'devices:', jax.devices())"
