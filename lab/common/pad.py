"""Pad rows so a shape divides the kernel's block size."""

from __future__ import annotations

import jax.numpy as jnp


def pad_rows(x, multiple: int):
    """Zero-pad axis 0 up to a multiple of `multiple`. Returns (padded, original_rows).

    π0.5's real row counts (968 prefix tokens, 10 or 15 action tokens) don't
    divide any sane block size. Zero rows produce zero output rows, which the
    caller slices off. The padded work is real cost we pay, so roofline numbers
    use the original row count.
    """
    rows = x.shape[0]
    padded_rows = -(-rows // multiple) * multiple
    if padded_rows == rows:
        return x, rows
    pad = [(0, padded_rows - rows)] + [(0, 0)] * (x.ndim - 1)
    return jnp.pad(x, pad), rows
