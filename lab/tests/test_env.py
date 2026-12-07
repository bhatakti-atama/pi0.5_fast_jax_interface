"""The lab environment works: right JAX, Pallas compiles on the GPU, TPU kernels simulate."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def test_jax_version():
    assert jax.__version__ == "0.12.1"


@pytest.mark.gpu
def test_gpu_pallas_smoke():
    def copy_kernel(x_ref, o_ref):
        o_ref[...] = x_ref[...]

    x = jnp.arange(16 * 128, dtype=jnp.float32).reshape(16, 128)
    out = pl.pallas_call(copy_kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype))(x)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(x))


def test_tpu_interpret_smoke():
    # A 2-step reduction: the VMEM scratch must persist across grid steps, which
    # is the TPU feature Lab 2's matmul accumulator relies on.
    def sum_kernel(x_ref, o_ref, acc_ref):
        @pl.when(pl.program_id(0) == 0)
        def _():
            acc_ref[...] = jnp.zeros_like(acc_ref)

        acc_ref[...] += x_ref[...]

        @pl.when(pl.program_id(0) == pl.num_programs(0) - 1)
        def _():
            o_ref[...] = acc_ref[...]

    x = jnp.ones((16, 128), jnp.float32)
    out = pl.pallas_call(
        sum_kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        grid=(2,),
        in_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
        scratch_shapes=[pltpu.VMEM((8, 128), jnp.float32)],
        interpret=pltpu.InterpretParams(),
    )(x)
    np.testing.assert_array_equal(np.asarray(out), np.full((8, 128), 2.0, np.float32))


def test_gpu_is_opt_in():
    # The project's RTX 3080 has faulty VRAM, so tests must not touch it unless
    # asked: with no JAX_PLATFORMS set by the user and no LAB_USE_GPU=1, the
    # lab runs on the CPU (interpret mode + TPU lowering need nothing else).
    import os

    import conftest

    if conftest.USER_JAX_PLATFORMS is None and os.environ.get("LAB_USE_GPU") != "1":
        assert jax.default_backend() == "cpu"
