import jax
import jax.numpy as jnp
import numpy as np
import pytest

from metrics import compare_actions
from models.pi05.config import get_config
from models.pi05.siglip import encode_image
from models.pi05.weights import random_params
from tests.helpers import FIXTURES_ROOT, need


def _tiny():
    cfg = get_config("tiny")
    return cfg, random_params(cfg, jax.random.key(0))["siglip"]


def test_tiny_shapes():
    cfg, p = _tiny()
    img = jax.random.uniform(jax.random.key(1), (2, 28, 28, 3), minval=-1, maxval=1)
    out = encode_image(p, cfg.siglip, img)
    assert out.shape == (2, 4, 64) and out.dtype == jnp.bfloat16


def test_tiny_batch_independence():
    cfg, p = _tiny()
    img = jax.random.uniform(jax.random.key(1), (2, 28, 28, 3), minval=-1, maxval=1)
    both = np.asarray(encode_image(p, cfg.siglip, img), np.float32)
    one = np.asarray(encode_image(p, cfg.siglip, img[1:]), np.float32)
    np.testing.assert_allclose(both[1:], one, atol=2e-2 * np.abs(one).max())


@pytest.fixture(scope="module")
def libero_params():
    need(FIXTURES_ROOT / "pi05_libero" / "activations")  # check for data before loading 6 GB of weights
    from models.pi05.weights import load_params
    from tests.helpers import CHECKPOINT_ROOT
    cfg = get_config("pi05_libero")
    return cfg, load_params(CHECKPOINT_ROOT / "pi05_libero" / "params", cfg)


@pytest.mark.checkpoint
@pytest.mark.parametrize("fid", ["f00", "f01"])
def test_matches_openpi_img_tokens(libero_params, fid):
    from parity_data import load_activations, load_model_inputs
    cfg, params = libero_params
    root = FIXTURES_ROOT / "pi05_libero"
    mi = load_model_inputs(need(root / "model_inputs"))[fid]
    acts = load_activations(need(root / "activations" / f"{fid}.npz"))
    fn = jax.jit(lambda p, x: encode_image(p, cfg.siglip, x))
    for slot in range(3):
        out = np.asarray(fn(params["siglip"], mi.images[slot][None])[0], np.float32)
        r = compare_actions(out, acts["img_tokens"][slot])
        print(f"{fid} slot {slot}: rel_l2 {r['rel_l2']:.2e} max_abs {r['max_abs']:.3e}")
        assert r["rel_l2"] <= 1e-2
