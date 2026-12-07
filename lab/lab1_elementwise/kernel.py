"""Lab 1: fused y = gelu(x·scale + bias) as a tiled Pallas kernel.

Why this kernel exists: it does ~10 FLOPs per element but moves 4 bytes per
element (2 read, 2 written, bf16). That's ~2.5 FLOPs/byte, far below any chip's
ridge point (~78 on the 3080, ~240 on a v5e; primer §2.2, §2.4), so its speed is
set entirely by memory bandwidth. A perfect kernel streams x from HBM and the
result back at full bandwidth, and does nothing else. That makes it the cleanest
way to learn how block sizes affect how well we use bandwidth.

How a Pallas kernel is organised (primer §3.3):
  - The output is cut into tiles ("blocks"). The *grid* says how many tiles
    there are; the kernel body runs once per tile (one "program").
  - Each input/output has a *BlockSpec*: the tile shape, plus an *index map*
    from grid position (i, j) to which tile that program sees.
  - Pallas copies each program's input tiles from HBM into fast on-chip memory
    before the body runs, and copies the output tile back afterwards. The body
    only sees *refs* to those on-chip tiles.

This file uses only features both backends support (grid, BlockSpec, refs), so
the same kernel compiles with Triton on the RTX 3080 and with Mosaic on a TPU.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

# 8192 × 8192 = 64M elements = 128 MiB in bf16: far bigger than any on-chip
# memory or cache (3080 L2: 5 MB; v5e VMEM: 128 MiB but the output doubles it),
# so every byte really comes from HBM and the measurement is honest.
LAB1_SHAPE = (8192, 8192)

# Largest block (elements per program) we let Triton compile on the GPU.
# Triton keeps a program's whole tile in registers. Past ~16K elements the 3080
# sweep only got slower (16K: 61% of peak BW, 32K: 40%) as registers spill to
# local memory, and compile time explodes (0.25 s at 8K elements, 32 s at 262K).
# Bigger blocks can't win, so they're refused rather than compiled.
# (History: this limit was first added because big-block runs returned corrupted
# values. That turned out to be faulty VRAM on this particular 3080, confirmed by
# memtest_vulkan, not Triton. See NOTES.md, "Faulty VRAM on this RTX 3080".)
MAX_TRITON_BLOCK_ELEMS = 32768

# Rough FLOPs per element for the roofline/cost estimate: multiply + add for the
# affine, ~8 for tanh-gelu's polynomial (0.5·y·(1 + tanh(c·(y + 0.044715·y³)))).
FLOPS_PER_ELEM = 10


def _gelu_affine_kernel(x_ref, scale_ref, bias_ref, o_ref):
    # One program = one (br, bc) tile of x. scale_ref/bias_ref are (1, bc): the
    # slice of per-column values for this tile's columns.
    #
    # Upcast to f32 before the math. bf16 keeps only 8 bits of precision
    # (primer §3.4); evaluating gelu's polynomial and tanh in bf16 would add
    # several rounding errors. The extra precision is free here: the chip is
    # waiting on memory anyway, so math is not the bottleneck.
    x = x_ref[...].astype(jnp.float32)
    y = x * scale_ref[...].astype(jnp.float32) + bias_ref[...].astype(jnp.float32)  # (1, bc) broadcasts over rows
    o_ref[...] = jax.nn.gelu(y, approximate=True).astype(o_ref.dtype)


# jax.jit matters here: an un-jitted pallas_call is traced and compiled again
# on every call (measured: 32 s per call with a (256, 1024) Triton block).
# block and interpret change the compiled program, so they are static: a new
# value means a new compile, cached afterwards.
@functools.partial(jax.jit, static_argnames=("block", "interpret"))
def gelu_affine(x, scale, bias, *, block=(32, 1024), interpret=False):
    """gelu(x·scale + bias) for x (R, C) bf16 and scale/bias (1, C), tiled into `block`.

    Default block (32, 1024): valid on both backends (TPU bf16 tiles want rows
    in multiples of 16 and columns in multiples of 128). Much larger blocks make
    Triton compile very slowly: it keeps a whole tile in GPU registers
    (measured compile time: 0.25 s at (8, 1024), 32 s at (256, 1024)); above
    MAX_TRITON_BLOCK_ELEMS they are refused on GPU (never faster).
    The Task 3 sweep picks the fastest block per device.

    `interpret=True` runs the kernel in Pallas's interpreter (any device, slow):
    checks correctness without needing the target hardware.
    """
    rows, cols = x.shape
    br, bc = block
    if rows % br or cols % bc:
        # Lab 1 uses shapes it chooses, so no padding: a non-dividing block is a
        # caller mistake, reported clearly instead of silently computing garbage.
        raise ValueError(f"x shape {(rows, cols)} is not divisible by block {(br, bc)}")
    if not interpret and jax.default_backend() == "gpu" and br * bc > MAX_TRITON_BLOCK_ELEMS:
        raise ValueError(
            f"block {(br, bc)} has {br * bc} elements; Triton blocks above {MAX_TRITON_BLOCK_ELEMS} "
            "are refused: they only got slower in the sweep (register spills) and compile very slowly "
            "(see MAX_TRITON_BLOCK_ELEMS)"
        )
    if scale.shape != (1, cols) or bias.shape != (1, cols):
        raise ValueError(f"scale/bias must be (1, {cols}), got {scale.shape} and {bias.shape}")

    # Grid: one program per tile. (rows/br) tiles down × (cols/bc) tiles across.
    grid = (rows // br, cols // bc)

    # Index maps return *block* coordinates, not element offsets: program (i, j)
    # gets x[i*br:(i+1)*br, j*bc:(j+1)*bc].
    tile = pl.BlockSpec((br, bc), lambda i, j: (i, j))
    # scale/bias have a single row, so their row block is always 0 whatever i
    # is; only the column block follows j. Every program in grid column j reads
    # the same small (1, bc) slice.
    per_column = pl.BlockSpec((1, bc), lambda i, j: (0, j))

    n = rows * cols
    itemsize = x.dtype.itemsize
    return pl.pallas_call(
        _gelu_affine_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=grid,
        in_specs=[tile, per_column, per_column],
        out_specs=tile,
        # Tells XLA how expensive this opaque call is, so it can schedule
        # surrounding work sensibly (it can't look inside a Pallas kernel).
        cost_estimate=pl.CostEstimate(
            flops=FLOPS_PER_ELEM * n,
            bytes_accessed=2 * itemsize * n + 2 * itemsize * cols,
            transcendentals=n,  # one tanh per element
        ),
        interpret=interpret,
    )(x, scale, bias)
