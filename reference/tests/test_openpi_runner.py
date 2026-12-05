import os

import numpy as np
import pytest
from openpi.policies import libero_policy

import openpi_runner
from fixtures import make_noise

pytestmark = pytest.mark.slow

@pytest.fixture(scope="module")
def policy():
    return openpi_runner.load_policy("pi05_libero")

def test_preallocate_disabled():
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"

def test_load_stays_small(policy):
    # Runs first among the model tests, so peak memory here is from loading only.
    # Weights are cast to bf16 on the CPU, so the GPU never holds float32 copies:
    # peak ~= bf16 model size (~6.2 GB), well under JAX's 7.75 GB default cap.
    peak = openpi_runner.peak_memory_bytes()
    assert peak is not None and peak < 7.0 * 1024**3


def test_model_space_shape_and_determinism(policy):
    obs = libero_policy.make_libero_example(); noise = make_noise(0, 10)
    a = openpi_runner.model_space_actions(policy, obs, noise)
    b = openpi_runner.model_space_actions(policy, obs, noise)
    assert a.shape == (10, 32) and a.dtype == np.float32
    assert np.array_equal(a, b)                       # same inputs + noise → same output

def test_noise_changes_output(policy):
    obs = libero_policy.make_libero_example()
    a = openpi_runner.model_space_actions(policy, obs, make_noise(0, 10))
    b = openpi_runner.model_space_actions(policy, obs, make_noise(1, 10))
    assert not np.allclose(a, b)

def test_device_call_matches_model_space(policy):
    obs = libero_policy.make_libero_example(); noise = make_noise(0, 10)
    out = openpi_runner.make_device_call(policy, obs, noise, num_steps=10)()
    assert np.array_equal(np.asarray(out)[0], openpi_runner.model_space_actions(policy, obs, noise))

def test_peak_memory_fits_card(policy):
    peak = openpi_runner.peak_memory_bytes()
    assert peak is None or peak < 10 * 1024**3
