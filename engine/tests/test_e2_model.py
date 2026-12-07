"""E2's prefix (skip config-absent slots, batched SigLIP) against E0's, on the tiny config.

Tolerance rel_l2 <= 1e-2, the same as test_prefix.TOKENS_TOL: the math is the same, but the
matmul shapes change, so bf16 rounding may too.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from models.pi05.config import get_config
from models.pi05.model import Inputs, compute_prefix, embed_prefix, sample_actions
from models.pi05.options import E0, VARIANTS
from models.pi05.weights import random_params
from tests.helpers import rel_l2

TOL = 1e-2


def _setup(masks=(True, True, False), cfg=None):
    cfg = cfg or get_config("tiny")
    params = random_params(cfg, jax.random.key(0))
    r = np.random.default_rng(0)
    n = cfg.max_token_len
    inp = Inputs(
        images=jnp.asarray(r.uniform(-1, 1, (1, 3, 28, 28, 3)), jnp.float32),
        image_masks=jnp.array([masks]),
        tokens=jnp.asarray(r.integers(0, cfg.vocab_size, (1, n)), jnp.int32),
        token_mask=jnp.arange(n)[None] < 7,
        state=jnp.zeros((1, 32), jnp.float32),
    )
    return cfg, params, inp


def _actions(cfg, params, inp, opts):
    noise = jax.random.normal(jax.random.key(1), (1, cfg.action_horizon, 32))
    fn = jax.jit(lambda p, i, x: sample_actions(p, cfg, i, x, num_steps=3, opts=opts))
    return np.asarray(fn(params, inp, noise), np.float32)


def _prefix(cfg, params, inp, opts):
    return jax.jit(lambda p, i: embed_prefix(p, cfg, i, opts))(params, inp)


def _kept(cfg):
    """Indices of E0's prefix positions that E2 keeps (every slot but the absent one, plus the text)."""
    p = cfg.siglip.num_patches
    idx = [s * p + j for s in cfg.present_slots for j in range(p)]
    return np.array(idx + list(range(cfg.num_slots * p, cfg.prefix_len)))


@pytest.mark.parametrize("name", ["skip_absent", "siglip_batched", "e2"])
def test_variant_actions_match_e0(name):
    cfg, params, inp = _setup()
    assert rel_l2(_actions(cfg, params, inp, VARIANTS[name]), _actions(cfg, params, inp, E0)) <= TOL


def test_e2_prefix_drops_only_absent_tokens():
    cfg, params, inp = _setup()
    t0, m0, _ = _prefix(cfg, params, inp, E0)
    t2, m2, ar2 = _prefix(cfg, params, inp, VARIANTS["e2"])
    keep = _kept(cfg)
    assert t2.shape[1] == cfg.prefix_len_for(VARIANTS["e2"]) == len(keep) and ar2.shape == (len(keep),)
    assert rel_l2(np.asarray(t2[0], np.float32), np.asarray(t0[0, keep], np.float32)) <= TOL
    assert np.array_equal(np.asarray(m2[0]), np.asarray(m0[0, keep]))


def test_e2_kv_cache_matches_e0_on_kept_positions():
    cfg, params, inp = _setup()
    (k0, v0), pm0 = jax.jit(lambda p, i: compute_prefix(p, cfg, i, E0))(params, inp)
    (k2, v2), pm2 = jax.jit(lambda p, i: compute_prefix(p, cfg, i, VARIANTS["e2"]))(params, inp)
    keep = _kept(cfg)
    # Same number of valid prefix tokens → identical text and suffix positions.
    assert int(pm0.sum()) == int(pm2.sum())
    # Compare only valid positions: masked ones (padding text) hold values nobody reads.
    valid = np.asarray(pm2[0])
    for a0, a2 in ((k0, k2), (v0, v2)):
        e0_kept = np.asarray(a0[:, 0], np.float32)[:, keep][:, valid]
        assert rel_l2(np.asarray(a2[:, 0], np.float32)[:, valid], e0_kept) <= TOL


def test_batched_siglip_matches_per_slot():
    cfg, params, inp = _setup()
    t0, m0, _ = _prefix(cfg, params, inp, E0)
    tb, mb, _ = _prefix(cfg, params, inp, VARIANTS["siglip_batched"])
    p = cfg.siglip.num_patches
    assert tb.shape == t0.shape and np.array_equal(np.asarray(mb), np.asarray(m0))
    for s in range(cfg.num_slots):  # each slot's span, in order base / left / right (blank slot included)
        span = slice(s * p, (s + 1) * p)
        assert rel_l2(np.asarray(tb[0, span], np.float32), np.asarray(t0[0, span], np.float32)) <= TOL, s


def test_e2_matches_e0_with_runtime_masked_slot():
    # Slot 0 is present in the config but masked for this one request (a camera dropout).
    cfg, params, inp = _setup(masks=(False, True, False))
    _, m2, _ = _prefix(cfg, params, inp, VARIANTS["e2"])
    assert not np.asarray(m2[0, : cfg.siglip.num_patches]).any()  # encoded, then masked
    assert rel_l2(_actions(cfg, params, inp, VARIANTS["e2"]), _actions(cfg, params, inp, E0)) <= TOL


def test_skip_is_noop_when_all_slots_present():
    cfg = dataclasses.replace(get_config("tiny"), present_slots=(0, 1, 2))
    cfg, params, inp = _setup(masks=(True, True, True), cfg=cfg)
    t2, m2, _ = _prefix(cfg, params, inp, VARIANTS["e2"])
    tb, mb, _ = _prefix(cfg, params, inp, VARIANTS["siglip_batched"])
    assert t2.shape[1] == cfg.prefix_len == cfg.prefix_len_for(VARIANTS["e2"])
    assert np.array_equal(np.asarray(t2), np.asarray(tb)) and np.array_equal(np.asarray(m2), np.asarray(mb))
