import jax
import numpy as np
import pytest

from metrics import compare_actions
from models.pi05.config import get_config
from models.pi05.model import compute_prefix, embed_prefix, inputs_from_numpy
from tests.helpers import CHECKPOINT_ROOT, FIXTURES_ROOT, need

pytestmark = pytest.mark.checkpoint


@pytest.fixture(scope="module")
def libero():
    need(FIXTURES_ROOT / "pi05_libero" / "activations")  # check for data before loading 6 GB of weights
    from models.pi05.weights import load_params
    cfg = get_config("pi05_libero")
    return cfg, load_params(CHECKPOINT_ROOT / "pi05_libero" / "params", cfg)


def _data(fid):
    from parity_data import load_activations, load_model_inputs
    root = FIXTURES_ROOT / "pi05_libero"
    mi = load_model_inputs(need(root / "model_inputs"))[fid]
    return mi, load_activations(need(root / "activations" / f"{fid}.npz"))


# Engine (JAX 0.12.1) vs openpi (JAX 0.5.3): the two compilers round bf16 intermediates
# differently, so activations drift ~1e-3 per layer even from identical inputs. Measured
# 2026-12-07: openpi's own prefix tokens through our layer 0 match to 4e-5, and our SigLIP run
# under JAX 0.5.3 is 99.96% bit-identical to openpi's. So a mismatch here is drift unless it
# jumps well past these limits; the action-level floor check (test_suffix) is the gate.
TOKENS_TOL = 1e-2  # measured worst 7e-3 (27 SigLIP layers)
KV_TOL = 3e-2  # measured worst 1.9e-2 (layer 17, inherits the image-token drift)


def _check(name, out, ref, tol):
    r = compare_actions(np.asarray(out, np.float32), ref)
    print(f"{name}: rel_l2 {r['rel_l2']:.2e} max_abs {r['max_abs']:.3e}")
    assert r["rel_l2"] <= tol, name


@pytest.mark.parametrize("fid", ["f00", "f01"])
def test_prefix_tokens_and_masks(libero, fid):
    cfg, params = libero
    mi, acts = _data(fid)
    tokens, mask, ar = jax.jit(lambda p, i: embed_prefix(p, cfg, i))(params, inputs_from_numpy(mi))
    _check(f"{fid} prefix_tokens", tokens[0], acts["prefix_tokens"], TOKENS_TOL)
    assert np.array_equal(np.asarray(mask[0]), acts["prefix_mask"])
    assert np.array_equal(np.asarray(ar), acts["prefix_ar_mask"])


@pytest.mark.parametrize("fid", ["f00", "f01"])
def test_kv_cache(libero, fid):
    cfg, params = libero
    mi, acts = _data(fid)
    (k, v), _ = jax.jit(lambda p, i: compute_prefix(p, cfg, i))(params, inputs_from_numpy(mi))
    for layer in (0, 17):
        _check(f"{fid} k[{layer}]", k[layer, 0], acts["kv_k"][layer], KV_TOL)
        _check(f"{fid} v[{layer}]", v[layer, 0], acts["kv_v"][layer], KV_TOL)
