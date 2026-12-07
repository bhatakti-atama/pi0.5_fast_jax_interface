import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from metrics import compare_actions
from models.pi05.config import get_config
from models.pi05.model import (
    Inputs, compute_prefix, embed_suffix, inputs_from_numpy, posemb_sincos, sample_actions, velocity,
)
from models.pi05.weights import random_params
from tests.helpers import CHECKPOINT_ROOT, FIXTURES_ROOT, PROJECT_ROOT, need


def _tiny_inputs(cfg):
    r = np.random.default_rng(0)
    n = cfg.max_token_len
    return Inputs(
        images=jnp.asarray(r.uniform(-1, 1, (1, 3, 28, 28, 3)), jnp.float32),
        image_masks=jnp.array([[True, True, False]]),
        tokens=jnp.asarray(r.integers(0, cfg.vocab_size, (1, n)), jnp.int32),
        token_mask=jnp.arange(n)[None] < 7,
        state=jnp.zeros((1, 32), jnp.float32),
    )


def _tiny_run(num_steps):
    cfg = get_config("tiny")
    params = random_params(cfg, jax.random.key(0))
    noise = jax.random.normal(jax.random.key(1), (1, cfg.action_horizon, 32))
    return sample_actions(params, cfg, _tiny_inputs(cfg), noise, num_steps=num_steps)


def test_tiny_sample_actions_shape_and_finite():
    out = _tiny_run(3)
    assert out.shape == (1, 4, 32) and out.dtype == jnp.float32 and bool(jnp.all(jnp.isfinite(out)))


def test_tiny_num_steps_changes_output():
    assert not np.allclose(np.asarray(_tiny_run(1)), np.asarray(_tiny_run(3)))


def test_posemb_sincos_matches_formula():
    t = jnp.array([0.0, 0.3, 1.0])
    out = np.asarray(posemb_sincos(t, 8, min_period=4e-3, max_period=4.0))
    period = 4e-3 * (4.0 / 4e-3) ** np.linspace(0, 1, 4)
    arg = np.asarray(t)[:, None] * (2 * np.pi / period)[None]
    # atol 2e-4: at t=1 the arguments reach ~1570 rad, where one float32 step is ~1.2e-4.
    np.testing.assert_allclose(out, np.concatenate([np.sin(arg), np.cos(arg)], -1), rtol=0, atol=2e-4)


# ---- real checkpoint vs openpi's saved activations (CPU, same device as the openpi run)

@pytest.fixture(scope="module")
def libero():
    need(FIXTURES_ROOT / "pi05_libero" / "activations")  # check for data before loading 6 GB of weights
    from models.pi05.weights import load_params
    cfg = get_config("pi05_libero")
    return cfg, load_params(CHECKPOINT_ROOT / "pi05_libero" / "params", cfg)


def _data(fid):
    from parity_data import load_activations, load_model_inputs
    root = FIXTURES_ROOT / "pi05_libero"
    return load_model_inputs(need(root / "model_inputs"))[fid], load_activations(need(root / "activations" / f"{fid}.npz"))


def _check(name, out, ref, tol=1e-2):
    r = compare_actions(np.asarray(out, np.float32), ref)
    print(f"{name}: rel_l2 {r['rel_l2']:.2e} max_abs {r['max_abs']:.3e}")
    assert r["rel_l2"] <= tol, name
    return r


def _floor():
    path = need(PROJECT_ROOT / "results" / "phase1" / "noise-floor-pi05_libero-cpu-vs-tpu.json")
    return json.loads(path.read_text())["results"]



@pytest.mark.checkpoint
@pytest.mark.parametrize("fid", ["f00", "f01"])
def test_suffix_embedding_and_first_velocity(libero, fid):
    cfg, params = libero
    mi, acts = _data(fid)
    noise = jnp.asarray(np.load(need(FIXTURES_ROOT / "pi05_libero" / "cpu" / f"{fid}.npz"))["noise"])[None]
    tokens, _, _, cond = jax.jit(lambda p, x: embed_suffix(p, cfg, x, jnp.ones((1,))))(params, noise)
    _check(f"{fid} suffix_tokens_t1", tokens[0], acts["suffix_tokens_t1"])
    _check(f"{fid} adarms_cond_t1", cond[0], acts["adarms_cond_t1"])
    def first_velocity(p, i, x):
        kv_cache, prefix_mask = compute_prefix(p, cfg, i)
        return velocity(p, cfg, kv_cache, prefix_mask, x, jnp.float32(1.0))

    v = jax.jit(first_velocity)(params, inputs_from_numpy(mi), noise)
    _check(f"{fid} v_t1", v[0], acts["v_t1"])


@pytest.mark.checkpoint
@pytest.mark.parametrize("fid", ["f00", "f01"])
def test_one_step_matches_openpi(libero, fid):
    """num_steps=1 must take exactly one Euler step. Compared as the implied velocity
    (actions - noise = dt * v): the raw 1-step actions are noise minus velocity, a small
    difference of large numbers, which inflates relative error without meaning anything."""
    cfg, params = libero
    mi, acts = _data(fid)
    fx = np.load(need(FIXTURES_ROOT / "pi05_libero" / "cpu" / f"{fid}.npz"))
    inp, noise = inputs_from_numpy(mi), jnp.asarray(fx["noise"])[None]
    one = np.asarray(jax.jit(lambda p, i, x: sample_actions(p, cfg, i, x, num_steps=1))(params, inp, noise)[0])
    _check(f"{fid} 1-step velocity", one - fx["noise"], acts["actions_1step"] - fx["noise"])


@pytest.mark.checkpoint
@pytest.mark.parametrize("fid", ["f00", "f01"])
def test_sample_actions_matches_openpi(libero, fid):
    """The gate (spec §7.3): 10-step actions vs openpi's on the same device, within the noise floor."""
    cfg, params = libero
    mi, _ = _data(fid)
    fx = np.load(need(FIXTURES_ROOT / "pi05_libero" / "cpu" / f"{fid}.npz"))
    inp, noise = inputs_from_numpy(mi), jnp.asarray(fx["noise"])[None]
    ten = jax.jit(lambda p, i, x: sample_actions(p, cfg, i, x, num_steps=10))(params, inp, noise)
    r = compare_actions(np.asarray(ten[0]), fx["model_actions"])
    floor = _floor()
    print(f"{fid} 10 steps: max_abs {r['max_abs']:.4f} (floor {floor['worst_max_abs']:.4f}) "
          f"rel_l2 {r['rel_l2']:.4f} (floor {floor['worst_rel_l2']:.4f})")
    assert r["max_abs"] <= floor["worst_max_abs"] and r["rel_l2"] <= floor["worst_rel_l2"]
