"""E9: the adaRMS modulation precomputed per step count. Tiny config, CPU.

Task 1 tests the pieces (the adaRMS split and the replayed time schedule); the E9 program's
tests compare it with E3 under the same rel_l2 <= 1e-2 tolerance as the E2/E3 tests.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from models.pi05 import gemma
from models.pi05 import model


def test_time_schedule_ten_steps():
    s = model.time_schedule(10)
    assert s.dtype == np.float32 and s.shape == (10,)
    # 0.79999995, not 0.8: the loop's time is a float32 running sum, and the table must match it.
    assert s[0] == np.float32(1.0) and s[1] == np.float32(0.9) and s[2] == np.float32(0.79999995)


def _real_loop_times(n: int) -> np.ndarray:
    """The times sample_actions' while_loop actually sees, recorded from the loop itself."""
    dt = -1.0 / n

    def step(carry):
        time, i, buf = carry
        return time + dt, i + 1, buf.at[i].set(time)

    def cond(carry):
        return model._continue(carry[0], dt)

    buf = jnp.full((n + 5,), jnp.nan, jnp.float32)  # room to notice extra iterations
    _, count, buf = jax.lax.while_loop(cond, step, (jnp.float32(1.0), jnp.int32(0), buf))
    return np.asarray(buf)[: int(count)]


@pytest.mark.parametrize("n", [*range(1, 13), 20, 50])
def test_time_schedule_matches_the_real_loop(n):
    np.testing.assert_array_equal(model.time_schedule(n), _real_loop_times(n))


def test_ada_split_equals_ada_rms_norm():
    r = np.random.default_rng(0)
    w = 16
    x = jnp.asarray(r.standard_normal((2, 5, w)), jnp.bfloat16)
    cond = jnp.asarray(r.standard_normal((2, w)), jnp.float32)
    kernel = jnp.asarray(r.standard_normal((w, 3 * w)) * 0.1, jnp.bfloat16)
    bias = jnp.asarray(r.standard_normal(3 * w) * 0.1, jnp.bfloat16)
    ref_out, ref_gate = gemma.ada_rms_norm(x, cond, kernel, bias)
    out, gate = gemma.ada_rms_apply(x, gemma.ada_modulation(cond, kernel, bias, x.dtype))
    np.testing.assert_array_equal(np.asarray(out, np.float32), np.asarray(ref_out, np.float32))
    np.testing.assert_array_equal(np.asarray(gate, np.float32), np.asarray(ref_gate, np.float32))
