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


# ---- Task 2: the table and the E9 program ----

from models.pi05.config import get_config  # noqa: E402
from models.pi05.options import VARIANTS  # noqa: E402
from models.pi05.weights import random_params  # noqa: E402
from tests.helpers import rel_l2  # noqa: E402

TOL = 1e-2


def _setup(batch: int = 1):
    cfg = get_config("tiny")
    params = random_params(cfg, jax.random.key(0))
    r = np.random.default_rng(0)
    n = cfg.max_token_len
    inp = model.Inputs(
        images=jnp.asarray(r.uniform(-1, 1, (batch, 3, 28, 28, 3)), jnp.float32),
        image_masks=jnp.array([[True, True, False]] * batch),
        tokens=jnp.asarray(r.integers(0, cfg.vocab_size, (batch, n)), jnp.int32),
        token_mask=jnp.broadcast_to(jnp.arange(n)[None] < 7, (batch, n)),
        state=jnp.zeros((batch, 32), jnp.float32),
    )
    noise = jax.random.normal(jax.random.key(1), (batch, cfg.action_horizon, 32))
    return cfg, params, inp, noise


def _e9_e3(cfg, params, inp, noise, num_steps):
    table = model.make_adarms_table_fn(cfg, num_steps)(params)
    a9 = model.make_sample_fn(cfg, num_steps, VARIANTS["e9"])(params, inp, noise, table)
    a3 = model.make_sample_fn(cfg, num_steps, VARIANTS["e3"])(params, inp, noise)
    return np.asarray(a9), np.asarray(a3)


def test_table_matches_inline_modulation():
    cfg, params, _, _ = _setup()
    num_steps = 3
    table = model.adarms_table(params, cfg, num_steps)
    ex = params["expert"]
    w = cfg.expert.width
    assert table.layers.shape == (num_steps, cfg.expert.depth, 2, 3 * w) and table.layers.dtype == jnp.bfloat16
    assert table.final.shape == (num_steps, 3 * w) and table.final.dtype == jnp.bfloat16
    for k, t in enumerate(model.time_schedule(num_steps)):
        cond = model.time_cond(params, cfg, jnp.asarray([t]))
        for l in range(cfg.expert.depth):
            for n, name in enumerate(("attn_norm", "mlp_norm")):
                ref = gemma.ada_modulation(cond, ex["layers"][name]["kernel"][l], ex["layers"][name]["bias"][l], jnp.bfloat16)[0]
                np.testing.assert_allclose(np.asarray(table.layers[k, l, n], np.float32), np.asarray(ref, np.float32),
                                           rtol=2**-7, atol=0)
        ref = gemma.ada_modulation(cond, ex["final_norm"]["kernel"], ex["final_norm"]["bias"], jnp.bfloat16)[0]
        np.testing.assert_allclose(np.asarray(table.final[k], np.float32), np.asarray(ref, np.float32), rtol=2**-7, atol=0)


@pytest.mark.parametrize("num_steps", [1, 3, 10])
def test_e9_matches_e3(num_steps):
    a9, a3 = _e9_e3(*_setup(), num_steps)
    assert rel_l2(a9, a3) <= TOL


def test_e9_matches_e3_batch_of_two():
    cfg, params, inp, noise = _setup(batch=2)
    inp = inp._replace(images=inp.images.at[1].multiply(-0.5))  # make the two rows differ in more than noise
    a9, a3 = _e9_e3(cfg, params, inp, noise, 3)
    assert not np.allclose(a9[0], a9[1])
    for row in range(2):
        assert rel_l2(a9[row], a3[row]) <= TOL


def _nan_adarms(params):
    """The params with every action-expert adaRMS kernel and bias replaced by NaN."""
    ex = dict(params["expert"])
    layers = dict(ex["layers"])
    for name in ("attn_norm", "mlp_norm"):
        layers[name] = jax.tree.map(lambda a: jnp.full_like(a, jnp.nan), layers[name])
    ex["layers"] = layers
    ex["final_norm"] = jax.tree.map(lambda a: jnp.full_like(a, jnp.nan), ex["final_norm"])
    return {**params, "expert": ex}


def test_e9_never_reads_adarms_kernels():
    # Parity shows E9 is close to E3; this shows the E9 program doesn't touch the kernels at all:
    # if any step still multiplied by them, NaN would spread into the actions.
    cfg, params, inp, noise = _setup()
    table = model.make_adarms_table_fn(cfg, 3)(params)
    fn = model.make_sample_fn(cfg, 3, VARIANTS["e9"])
    real = np.asarray(fn(params, inp, noise, table))
    nan = np.asarray(fn(_nan_adarms(params), inp, noise, table))
    assert np.isfinite(nan).all()
    np.testing.assert_array_equal(nan, real)


def test_e9_without_table_raises():
    cfg, params, inp, noise = _setup()
    with pytest.raises(ValueError, match="precompute_adarms"):
        model.make_sample_fn(cfg, 3, VARIANTS["e9"])(params, inp, noise)


def test_e3_ignores_table_argument():
    cfg, params, inp, noise = _setup()
    table = model.make_adarms_table_fn(cfg, 3)(params)
    fn = model.make_sample_fn(cfg, 3, VARIANTS["e3"])
    np.testing.assert_array_equal(np.asarray(fn(params, inp, noise, table)), np.asarray(fn(params, inp, noise)))


def test_e9_with_table_for_other_step_count_raises():
    # JAX clamps out-of-range indices, so a 3-row table in a 10-step loop would silently reuse
    # row 2 for steps 3-9: wrong actions, no error. Refuse it at trace time instead.
    cfg, params, inp, noise = _setup()
    table3 = model.make_adarms_table_fn(cfg, 3)(params)
    with pytest.raises(ValueError, match="num_steps"):
        model.make_sample_fn(cfg, 10, VARIANTS["e9"])(params, inp, noise, table3)
