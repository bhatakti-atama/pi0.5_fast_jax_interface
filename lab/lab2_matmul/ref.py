"""Plain-jnp matmul reference (and input maker) for Lab 2."""

import jax
import jax.numpy as jnp


def matmul_ref(a, b, *, dtype=jnp.bfloat16):
    """a @ b computed in float32, returned as `dtype`.

    With dtype=float32 this is the correctness oracle; the kernel's bf16
    output is compared against it with bf16 tolerance.
    """
    return jnp.dot(a.astype(jnp.float32), b.astype(jnp.float32)).astype(dtype)


def make_ab(mkn, seed):
    """Fixed random bf16 operands, scaled like real activations and weights
    (activations ~N(0,1), weights ~N(0, 1/K) so outputs stay ~N(0,1))."""
    m, k, n = mkn
    ka, kb = jax.random.split(jax.random.key(seed))
    a = jax.random.normal(ka, (m, k)).astype(jnp.bfloat16)
    b = (jax.random.normal(kb, (k, n)) / jnp.sqrt(k)).astype(jnp.bfloat16)
    return a, b
