"""Plain-jnp reference for Lab 1. Obvious, not clever: it is both the correctness
oracle and the XLA baseline the kernel is benchmarked against."""

import jax
import jax.numpy as jnp


def gelu_affine_ref(x, scale, bias, *, dtype=None):
    """gelu(x·scale + bias), computed in float32, returned as `dtype` (default: x's dtype).

    gelu uses the tanh approximation (`approximate=True`), the form used inside
    transformer MLPs. `scale` and `bias` are (1, C): one value per column,
    broadcast down the rows, like a layer's per-feature affine.
    """
    y = x.astype(jnp.float32) * scale.astype(jnp.float32) + bias.astype(jnp.float32)
    return jax.nn.gelu(y, approximate=True).astype(dtype or x.dtype)


def make_inputs(shape, seed):
    """Fixed, realistic inputs: x ~ N(0, 2²); per-column scale in [0.5, 1.5] and bias ~ N(0, 0.5²).

    Random but non-symmetric on purpose, so a kernel that reads the wrong tile
    or the wrong column of scale gives a visibly different answer.
    """
    kx, ks, kb = jax.random.split(jax.random.key(seed), 3)
    _, cols = shape
    x = (2 * jax.random.normal(kx, shape)).astype(jnp.bfloat16)
    scale = jax.random.uniform(ks, (1, cols), minval=0.5, maxval=1.5).astype(jnp.bfloat16)
    bias = (0.5 * jax.random.normal(kb, (1, cols))).astype(jnp.bfloat16)
    return x, scale, bias
