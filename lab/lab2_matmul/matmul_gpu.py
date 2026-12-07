"""Lab 2, GPU (Triton) version: C = A @ B with the K loop *inside* each program.

Same math as matmul_tpu.py, different structure, because the backends promise
different things:

  - Mosaic (TPU) runs grid steps in order on one core, so the K reduction can be
    a grid axis with an accumulator that persists between steps.
  - Triton (GPU) launches all programs as independent thread blocks, in no
    guaranteed order and many at once. Nothing can carry over between grid
    steps, so each program owns one output tile and loops over K itself:

    for (i, j) in grid, all at once:     one Triton program per output tile
      acc = 0                            (in registers)
      for k in range(K // bk):           fori_loop inside the kernel
        acc += A[i, k-slice] @ B[k-slice, j]    (tensor cores, f32 accumulate)
      C[i, j] = acc

The BlockSpecs hand each program a full-K strip of A (bm × K) and of B (K × bn).
On GPU these are pointer windows into HBM, not copies: only the bk-wide slices
read inside the loop are actually loaded.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pltriton

from lab2_matmul._common import prepare


def _matmul_kernel(a_ref, b_ref, o_ref, *, bk: int):
    bm, k_dim = a_ref.shape
    bn = b_ref.shape[1]

    def step(kb, acc):
        # pl.ds(start, size) = a dynamic slice of the ref: this iteration's K window.
        a = a_ref[:, pl.ds(kb * bk, bk)]
        b = b_ref[pl.ds(kb * bk, bk), :]
        # f32 accumulation for the same reason as on TPU (primer §3.4).
        return acc + jnp.dot(a, b, preferred_element_type=jnp.float32)

    acc = jax.lax.fori_loop(0, k_dim // bk, step, jnp.zeros((bm, bn), jnp.float32))
    o_ref[...] = acc.astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=("bm", "bn", "bk", "num_warps", "num_stages", "interpret"))
def matmul_gpu(a, b, *, bm=64, bn=128, bk=32, num_warps=4, num_stages=3, interpret=False):
    """(M, K) @ (K, N) bf16 → (M, N) bf16 on the Triton backend. M padded; K, N must divide.

    num_warps: threads per program ÷ 32. num_stages: how many K slices Triton
    prefetches ahead (software pipelining, the GPU cousin of TPU double buffering).
    """
    a_p, m, bm = prepare(a, b, bm, bn, bk, pow2=True)
    mp, k_dim = a_p.shape
    n = b.shape[1]

    out = pl.pallas_call(
        functools.partial(_matmul_kernel, bk=bk),
        out_shape=jax.ShapeDtypeStruct((mp, n), a.dtype),
        grid=(mp // bm, n // bn),
        in_specs=[
            pl.BlockSpec((bm, k_dim), lambda i, j: (i, 0)),  # all of K for row block i
            pl.BlockSpec((k_dim, bn), lambda i, j: (0, j)),  # all of K for column block j
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j: (i, j)),
        compiler_params=pltriton.CompilerParams(num_warps=num_warps, num_stages=num_stages),
        cost_estimate=pl.CostEstimate(
            flops=2 * mp * k_dim * n,
            bytes_accessed=2 * (mp * k_dim + k_dim * n + mp * n),
            transcendentals=0,
        ),
        interpret=interpret,
    )(a_p, b)
    return out[:m]
