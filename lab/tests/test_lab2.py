"""Lab 2: tiled matmul kernels (Triton-style and Mosaic-style) match the f32 reference."""

import jax
import jax.numpy as jnp
import pytest

from common.check import assert_close
from lab2_matmul.matmul_gpu import matmul_gpu
from lab2_matmul.matmul_tpu import matmul_tpu
from lab2_matmul.ref import make_ab, matmul_ref
from lab2_matmul.shapes import LAB2_SHAPES

# 100, 10 and 15 rows exercise padding (10 = LIBERO and 15 = DROID action tokens).
SMALL = [(64, 256, 256), (16, 512, 1024), (100, 256, 512), (10, 1024, 4096), (15, 1024, 4096)]


@pytest.mark.parametrize("mkn", SMALL)
def test_tpu_kernel_interpret(mkn):
    a, b = make_ab(mkn, seed=0)
    out = matmul_tpu(a, b, bm=16, bn=128, bk=128, interpret=True)
    assert out.shape == (mkn[0], mkn[2]) and out.dtype == jnp.bfloat16
    assert_close(out, matmul_ref(a, b, dtype=jnp.float32))


@pytest.mark.parametrize("mkn", SMALL)
def test_gpu_kernel_interpret(mkn):
    a, b = make_ab(mkn, seed=0)
    out = matmul_gpu(a, b, bm=16, bn=64, bk=32, interpret=True)
    assert out.shape == (mkn[0], mkn[2]) and out.dtype == jnp.bfloat16
    assert_close(out, matmul_ref(a, b, dtype=jnp.float32))


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["prefix_mlp", "suffix_mlp"])
def test_gpu_kernel_real_shapes(name):
    a, b = make_ab(LAB2_SHAPES[name], seed=1)
    assert_close(matmul_gpu(a, b), matmul_ref(a, b, dtype=jnp.float32))


@pytest.mark.tpu
@pytest.mark.parametrize("name", ["prefix_mlp", "suffix_mlp"])
def test_tpu_kernel_real_shapes(name):
    a, b = make_ab(LAB2_SHAPES[name], seed=1)
    assert_close(matmul_tpu(a, b), matmul_ref(a, b, dtype=jnp.float32))


@pytest.mark.parametrize("kernel,blocks", [(matmul_tpu, dict(bm=16, bn=128, bk=128)),
                                           (matmul_gpu, dict(bm=16, bn=64, bk=32))])
def test_reduction_axis_accumulates_not_overwrites(kernel, blocks):
    # Every output = sum of 512 ones = 512. A kernel that overwrites its
    # accumulator per K block instead of adding would give 128 (or 32).
    a = jnp.ones((16, 512), jnp.bfloat16)
    b = jnp.ones((512, 128), jnp.bfloat16)
    out = kernel(a, b, interpret=True, **blocks)
    assert float(out.min()) == 512.0 and float(out.max()) == 512.0


@pytest.mark.parametrize("kernel", [matmul_tpu, matmul_gpu])
def test_rejects_non_dividing_k(kernel):
    with pytest.raises(ValueError, match="K"):
        kernel(*make_ab((16, 300, 128), 0), bm=16, bn=128, bk=128, interpret=True)


@pytest.mark.parametrize("kernel", [matmul_tpu, matmul_gpu])
def test_rejects_non_dividing_n(kernel):
    with pytest.raises(ValueError, match="N"):
        kernel(*make_ab((16, 256, 200), 0), bm=16, bn=128, bk=128, interpret=True)


def test_wrappers_are_jitted():
    assert hasattr(matmul_tpu, "lower") and hasattr(matmul_gpu, "lower")


@pytest.mark.gpu
def test_amortized_xla_baseline_is_not_merged():
    # If the 16 timed matmuls share one input, XLA's dot-merger pass concatenates
    # all 16 weight matrices into one array first (a 128 MB copy) and the XLA
    # baseline looks 2.4x slower than it is. Each matmul must get its own input.
    from lab2_matmul.bench import _amortized, _operands

    xla_mm = lambda a, b: jnp.dot(a, b, preferred_element_type=jnp.float32).astype(jnp.bfloat16)  # noqa: E731
    as_, bs = _operands((16, 1024, 4096), reps=16)
    hlo = _amortized(xla_mm).lower(as_, bs).compile().as_text()
    assert "concatenate" not in hlo


@pytest.mark.gpu
@pytest.mark.parametrize("m", [33, 40, 48, 50])
def test_gpu_kernel_small_m_not_power_of_two(m):
    # Phase 3 sends 10-50 action rows. Triton blocks must be powers of two, so
    # the shrunk row block for M=40 must be 64, not 48 (which crashed lowering).
    a, b = make_ab((m, 1024, 4096), seed=2)
    assert_close(matmul_gpu(a, b), matmul_ref(a, b, dtype=jnp.float32))


def test_single_rep_timing_returns_plain_bf16_output():
    # With one matmul per timed call, the timed function must be just the matmul
    # (bf16 out). Converting to f32 and summing let XLA fold the convert into its
    # own gemm while the Pallas kernel paid for a separate pass: an unfair baseline.
    from lab2_matmul.bench import _amortized

    xla_mm = lambda a, b: jnp.dot(a, b, preferred_element_type=jnp.float32).astype(jnp.bfloat16)  # noqa: E731
    a, b = make_ab((16, 256, 256), 0)
    assert _amortized(xla_mm)([a], [b]).dtype == jnp.bfloat16
