"""Checks that openpi's environment is installed the way the rest of Phase 1 expects."""

import os

import jax
import openpi  # noqa: F401  (importing is the test)


def test_jax_version_is_openpi_pin():
    # openpi pins JAX 0.5.3. Pallas and XLA behaviour changes between releases,
    # so every baseline number is tied to this exact version.
    assert jax.__version__ == "0.5.3"


def test_jax_sees_accelerator():
    # "gpu" locally; the Colab runbook sets EXPECT_PLATFORM=tpu.
    assert jax.devices()[0].platform == os.environ.get("EXPECT_PLATFORM", "gpu")


def test_openpi_importable():
    from openpi.training import config

    assert config.get_config("pi05_libero").model.action_horizon == 10
