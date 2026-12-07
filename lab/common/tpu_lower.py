"""Compile-check TPU kernels on any machine, without a TPU (and without touching a GPU).

`jax.jit(f).trace(...).lower(lowering_platforms=("tpu",))` runs JAX's lowering
for a TPU target even when no TPU is attached. For a Pallas TPU kernel that
means the real Pallas → Mosaic front end runs: block shapes are checked against
TPU tiling rules (multiples of (8, 128), bf16 packing...), and the kernel body is
turned into a Mosaic kernel. Most mistakes that would otherwise only show up
on Colab are caught here, in seconds.

What it can't catch: VMEM out-of-memory and other errors from the *final*
Mosaic compile, which happens on a real TPU. Those still show up (as recorded
failures) in the Colab sweep.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp


def spec(shape, dtype=jnp.bfloat16) -> jax.ShapeDtypeStruct:
    """A shape-only stand-in for an array: lowering needs shapes and dtypes, not data."""
    return jax.ShapeDtypeStruct(tuple(shape), dtype)


def lower_for_tpu(fn: Callable, *arg_specs: jax.ShapeDtypeStruct) -> str:
    """Lower `fn(*args)` for a TPU and return the lowered program as text.

    Raises whatever the Pallas TPU lowering raises (usually ValueError with the
    rule that was broken) if the kernel can't be built for a TPU.
    """
    return jax.jit(fn).trace(*arg_specs).lower(lowering_platforms=("tpu",)).as_text()
