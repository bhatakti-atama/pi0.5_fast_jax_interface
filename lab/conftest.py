"""Shared pytest setup for the Pallas lab."""

import os

# Which devices JAX may use, decided before JAX starts.
# Default: CPU only. The project's RTX 3080 has faulty VRAM (memtest_vulkan,
# 2026-12-07), and the local checks don't need a GPU: interpret-mode tests
# simulate kernels on the CPU, and tests/test_tpu_lowering.py compiles TPU
# kernels for a TPU without one. Opt in to the GPU with LAB_USE_GPU=1; an
# explicit JAX_PLATFORMS (e.g. "tpu,cpu" on Colab) is always respected.
USER_JAX_PLATFORMS = os.environ.get("JAX_PLATFORMS")
if USER_JAX_PLATFORMS is None and os.environ.get("LAB_USE_GPU") != "1":
    os.environ["JAX_PLATFORMS"] = "cpu"

# Also before JAX starts: by default JAX grabs 75% of GPU memory up front,
# which hides how much a kernel really needs and can starve other processes.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import pytest  # noqa: E402


def pytest_collection_modifyitems(config, items):
    # Device-specific tests run only where that backend exists. Interpret-mode
    # tests carry no marker and run everywhere (they simulate the kernel on any device).
    backend = jax.default_backend()
    for item in items:
        for marker in ("gpu", "tpu"):
            if marker in item.keywords and backend != marker:
                item.add_marker(pytest.mark.skip(reason=f"needs a {marker}, running on {backend}"))
