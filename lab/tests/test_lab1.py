"""Lab 1: the fused gelu(x·scale + bias) kernel matches the jnp reference."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from common.check import assert_close
from lab1_elementwise.kernel import LAB1_SHAPE, MAX_TRITON_BLOCK_ELEMS, gelu_affine
from lab1_elementwise.ref import gelu_affine_ref, make_inputs

SHAPES_BLOCKS = [((256, 256), (64, 128)), ((1024, 4096), (256, 1024)), ((512, 2048), (16, 2048))]


@pytest.mark.parametrize("shape,block", SHAPES_BLOCKS)
def test_matches_reference_interpret(shape, block):
    x, s, b = make_inputs(shape, seed=0)
    out = gelu_affine(x, s, b, block=block, interpret=True)
    assert out.dtype == jnp.bfloat16 and out.shape == shape
    assert_close(out, gelu_affine_ref(x, s, b, dtype=jnp.float32))


# GPU cases keep blocks at or under MAX_TRITON_BLOCK_ELEMS (see kernel.py).
GPU_SHAPES_BLOCKS = [((256, 256), (64, 128)), ((1024, 4096), (32, 1024)), ((512, 2048), (16, 2048)),
                     (LAB1_SHAPE, (32, 1024))]


@pytest.mark.gpu
@pytest.mark.parametrize("shape,block", GPU_SHAPES_BLOCKS)
def test_matches_reference_gpu(shape, block):
    x, s, b = make_inputs(shape, seed=1)
    out = gelu_affine(x, s, b, block=block)
    assert out.dtype == jnp.bfloat16 and out.shape == shape
    assert_close(out, gelu_affine_ref(x, s, b, dtype=jnp.float32))


def test_scale_and_bias_are_per_column():
    # x = 1, scale[j] = j/64, bias[j] = -j/128: column j must equal gelu(j/128).
    # A wrong scale/bias index map (e.g. following the row index) breaks this.
    rows, cols = 64, 256
    j = jnp.arange(cols, dtype=jnp.float32)
    x = jnp.ones((rows, cols), jnp.bfloat16)
    scale = (j / 64).astype(jnp.bfloat16)[None, :]
    bias = (-j / 128).astype(jnp.bfloat16)[None, :]
    out = gelu_affine(x, scale, bias, block=(16, 128), interpret=True)
    expected = jax.nn.gelu(scale.astype(jnp.float32) + bias.astype(jnp.float32), approximate=True)
    assert_close(out, jnp.broadcast_to(expected, (rows, cols)))
    np.testing.assert_array_equal(np.asarray(out[0]), np.asarray(out[-1]))


def test_rejects_non_dividing_block():
    with pytest.raises(ValueError, match=r"\(1000, 1024\).*\(256, 1024\)"):
        gelu_affine(*make_inputs((1000, 1024), 0), block=(256, 1024), interpret=True)


def test_wrapper_is_jitted():
    # Un-jitted, every call re-traces and re-compiles the Pallas kernel (measured:
    # 32 s per call for a (256, 1024) Triton block). Jitted, compilation is cached.
    assert hasattr(gelu_affine, "lower"), "gelu_affine must be wrapped in jax.jit"


@pytest.mark.gpu
def test_gpu_rejects_blocks_over_triton_limit():
    # Blocks above the limit spill registers, run slower and take up to 30 s to
    # compile on the 3080, so the wrapper refuses them with a clear error.
    assert MAX_TRITON_BLOCK_ELEMS == 32768
    with pytest.raises(ValueError, match="Triton"):
        gelu_affine(*make_inputs((1024, 4096), 0), block=(64, 1024))


def test_interpret_allows_large_blocks():
    out = gelu_affine(*make_inputs((512, 1024), 0), block=(256, 1024), interpret=True)
    assert out.shape == (512, 1024)
