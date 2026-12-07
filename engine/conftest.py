"""Shared pytest setup for the engine."""

import os

# Which devices JAX may use, decided before JAX starts.
# Default: CPU only. The project's RTX 3080 has faulty VRAM (memtest_vulkan,
# 2026-12-07); local checks run on the CPU and real-TPU checks run on Colab.
# An explicit JAX_PLATFORMS (e.g. "tpu,cpu" on Colab) is always respected.
if "JAX_PLATFORMS" not in os.environ:
    os.environ["JAX_PLATFORMS"] = "cpu"

import jax  # noqa: E402
import pytest  # noqa: E402

from tests.helpers import CHECKPOINT_ROOT  # noqa: E402


def pytest_collection_modifyitems(config, items):
    backend = jax.default_backend()
    have_checkpoint = (CHECKPOINT_ROOT / "pi05_libero" / "params").exists()
    for item in items:
        if "tpu" in item.keywords and backend != "tpu":
            item.add_marker(pytest.mark.skip(reason=f"needs a tpu, running on {backend}"))
        if "checkpoint" in item.keywords and not have_checkpoint:
            item.add_marker(pytest.mark.skip(reason=f"no local checkpoint under {CHECKPOINT_ROOT}"))
