"""TPU kernels compile (lower to Mosaic) for a TPU, checked on any machine, no TPU needed.

Lowering runs the Pallas TPU front end, which enforces block-shape rules and
builds the Mosaic kernel. It can't catch VMEM out-of-memory: that only shows in
the final compile on a real TPU.
"""

import functools

import jax.numpy as jnp
import pytest

from common.tpu_lower import lower_for_tpu, spec
from lab1_elementwise.kernel import LAB1_SHAPE, gelu_affine
from lab2_matmul.matmul_tpu import matmul_tpu
from lab2_matmul.shapes import LAB2_SHAPES


def test_lowering_produces_a_mosaic_kernel():
    m, k, n = LAB2_SHAPES["suffix_mlp"]
    text = lower_for_tpu(functools.partial(matmul_tpu, bn=1024, bk=1024), spec((m, k)), spec((k, n)))
    assert "tpu_custom_call" in text


@pytest.mark.parametrize("name", ["prefix_mlp", "suffix_mlp"])
@pytest.mark.parametrize("blocks", [dict(), dict(bm=512, bn=1024, bk=2048)])
def test_matmul_tpu_lowers_at_real_shapes(name, blocks):
    m, k, n = LAB2_SHAPES[name]
    if blocks.get("bk", 0) > k:
        blocks = {**blocks, "bk": k}
    lower_for_tpu(functools.partial(matmul_tpu, **blocks), spec((m, k)), spec((k, n)))


@pytest.mark.parametrize("block", [(16, 1024), (512, 1024), (512, 2048)])
def test_gelu_lowers_at_lab_shape(block):
    rows, cols = LAB1_SHAPE
    lower_for_tpu(functools.partial(gelu_affine, block=block), spec((rows, cols)), spec((1, cols)), spec((1, cols)))


def test_invalid_tpu_block_is_caught_without_a_tpu():
    # bn=100 isn't a multiple of 128 lanes: the Pallas TPU lowering refuses it.
    with pytest.raises(ValueError, match="divisible by 8"):
        lower_for_tpu(functools.partial(matmul_tpu, bm=256, bn=100, bk=512), spec((968, 2048)), spec((2048, 1600)))


def test_spec_defaults_to_bf16():
    assert spec((2, 3)).dtype == jnp.bfloat16 and spec((2, 3)).shape == (2, 3)
