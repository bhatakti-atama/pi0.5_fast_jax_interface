import jax
import numpy as np
import pytest

from tests.test_engine import tiny_engine

pytestmark = pytest.mark.tpu


def test_backend_is_tpu():
    assert jax.default_backend() == "tpu"


def test_tiny_engine_runs_on_tpu():
    eng = tiny_engine()
    out = eng.model_actions(eng.preprocessor.inputs({"seed": 0}), np.zeros((4, 32), np.float32), num_steps=3)
    assert out.shape == (4, 32) and np.isfinite(out).all()
