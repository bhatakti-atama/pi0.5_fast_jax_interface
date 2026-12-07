"""Lab 2, TPU (Mosaic) version: C = A @ B with K on the grid and a VMEM accumulator.

The plan, in the shape the Pallas TPU docs teach:

    for i in M blocks:            ┐ "parallel": independent output tiles, any order
      for j in N blocks:          ┘
        acc = 0                   (in VMEM, the TPU's on-chip scratchpad; primer §2.1, §2.4)
        for k in K blocks:        "arbitrary": must run in order, acc carries over
          acc += A[i, k] @ B[k, j]    (bf16 inputs, f32 accumulate, on the MXU)
        C[i, j] = acc

All three loops are the *grid*. Pallas turns the k loop into a pipeline: while
the MXU multiplies tile k, the DMA engine is already copying tile k+1 from HBM
into VMEM (double buffering). That overlap is why a well-tiled kernel can keep
the matrix unit busy instead of waiting on memory.

Why K is last and "arbitrary": the accumulator is only correct if every k step
for one (i, j) runs in sequence on the same core. Marking K "parallel" would
let the compiler split or reorder those steps and the sums would be wrong.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from lab2_matmul._common import prepare


def _matmul_kernel(a_ref, b_ref, o_ref, acc_ref):
    k = pl.program_id(2)

    # First K step for this output tile: start the running sum at zero.
    @pl.when(k == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    # f32 accumulation: summing K=2048 bf16 products in bf16 would lose most of
    # the low bits (bf16 has 8 bits of precision; primer §3.4). The MXU takes
    # bf16 inputs and accumulates in f32 natively, so this costs nothing.
    acc_ref[...] += jnp.dot(a_ref[...], b_ref[...], preferred_element_type=jnp.float32)

    # Last K step: the sum is complete; write it out once, as bf16.
    @pl.when(k == pl.num_programs(2) - 1)
    def _():
        o_ref[...] = acc_ref[...].astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=("bm", "bn", "bk", "interpret"))
def matmul_tpu(a, b, *, bm=256, bn=512, bk=512, interpret=False):
    """(M, K) @ (K, N) bf16 → (M, N) bf16. M is padded to the row block; K, N must divide.

    Default blocks: (256×512) bf16 A tile + (512×512) B tile + (256×512) f32
    accumulator ≈ 1.8 MiB, double-buffered ≈ 3 MiB: comfortably inside VMEM,
    and multiples of the 128×128 MXU. The Task 5 sweep tunes them.
    """
    a_p, m, bm = prepare(a, b, bm, bn, bk)
    mp, k_dim = a_p.shape
    n = b.shape[1]

    out = pl.pallas_call(
        _matmul_kernel,
        out_shape=jax.ShapeDtypeStruct((mp, n), a.dtype),
        grid=(mp // bm, n // bn, k_dim // bk),
        in_specs=[
            pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),  # A tile: row block i, K block k
            pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),  # B tile: K block k, column block j
        ],
        # The output index map ignores k: all K steps of one (i, j) write the
        # same output tile, which stays in VMEM until (i, j) changes.
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
        scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
        cost_estimate=pl.CostEstimate(
            flops=2 * mp * k_dim * n,
            bytes_accessed=2 * (mp * k_dim + k_dim * n + mp * n),
            transcendentals=0,
        ),
        # pltpu.InterpretParams simulates TPU semantics (VMEM scratch, grid order)
        # on any device, so this kernel is testable without a TPU.
        interpret=pltpu.InterpretParams() if interpret else False,
    )(a_p, b)
    return out[:m]
