import jax
import jax.numpy as jnp
import numpy as np

from models.pi05.config import get_config
from models.pi05.gemma import apply_rope, make_attn_mask, prefix_forward, rms_norm
from models.pi05.weights import random_params


def test_make_attn_mask_prefix_lm():
    m = make_attn_mask(jnp.array([[1, 1, 1, 0]], bool), jnp.array([0, 0, 1, 1], bool))
    expected = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0]], bool)
    assert m.shape == (1, 4, 4) and np.array_equal(np.asarray(m[0]), expected)


def test_rope_position_zero_is_identity():
    x = jax.random.normal(jax.random.key(0), (1, 3, 2, 16)).astype(jnp.bfloat16)
    out = apply_rope(x, positions=jnp.zeros((1, 3), jnp.int32))
    assert out.dtype == jnp.bfloat16 and np.array_equal(np.asarray(out), np.asarray(x))


def test_rms_norm_dtype_and_value():
    x = jax.random.normal(jax.random.key(0), (2, 5, 64)).astype(jnp.bfloat16)
    scale = (0.1 * jax.random.normal(jax.random.key(1), (64,))).astype(jnp.bfloat16)
    out = rms_norm(x, scale)
    x32, s32 = np.asarray(x, np.float32), np.asarray(scale, np.float32)
    ref = x32 / np.sqrt(np.mean(x32**2, -1, keepdims=True) + 1e-6) * (1 + s32)
    assert out.dtype == jnp.bfloat16
    np.testing.assert_allclose(np.asarray(out, np.float32), ref, rtol=2**-7, atol=2**-7)


def test_prefix_forward_tiny_shapes():
    cfg = get_config("tiny")
    p = random_params(cfg, jax.random.key(0))["llm"]
    x = jax.random.normal(jax.random.key(1), (1, 5, 64)).astype(jnp.bfloat16)
    mask = make_attn_mask(jnp.ones((1, 5), bool), jnp.zeros((5,), bool))
    k, v = prefix_forward(p, cfg.llm, x, mask, jnp.arange(5)[None])
    assert k.shape == v.shape == (2, 1, 5, 1, 16)
    assert k.dtype == jnp.bfloat16 and bool(jnp.all(jnp.isfinite(k.astype(jnp.float32))))
