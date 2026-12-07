"""Shared lab helpers: roofline math, accuracy checks, padding, benchmarking."""

import time

import jax.numpy as jnp
import numpy as np
import pytest

from common.check import assert_close
from common.kbench import bench, sweep
from common.pad import pad_rows
from common.roofline import Cost, Peak, achieved, matmul_cost, peak_for


def test_peak_for_known_and_unknown():
    assert peak_for("TPU v5 lite") == Peak(197e12, 819e9)
    assert peak_for("NVIDIA GeForce RTX 3080") == Peak(59e12, 760e9)
    assert peak_for("TPU v4") is None


def test_matmul_cost_bytes_and_intensity():
    c = matmul_cost(16, 1024, 4096)
    assert c.flops == 2 * 16 * 1024 * 4096
    assert c.bytes == 16 * 1024 * 2 + 1024 * 4096 * 2 + 16 * 4096 * 2
    assert c.intensity == pytest.approx(c.flops / c.bytes)
    assert matmul_cost(16, 1024, 4096, w_bits=4).bytes == 16 * 1024 * 2 + 1024 * 4096 // 2 + 16 * 4096 * 2


def test_ideal_ms_takes_the_slower_roof():
    p = Peak(flops=1e12, bytes_per_s=1e9)
    assert Cost(flops=1e9, bytes=1e9).ideal_ms(p) == pytest.approx(1000.0)  # memory-bound
    assert Cost(flops=1e13, bytes=1.0).ideal_ms(p) == pytest.approx(10000.0)  # compute-bound


def test_achieved_with_peak():
    a = achieved(Cost(flops=2e9, bytes=1e9), 2.0, Peak(flops=1e12, bytes_per_s=1e12))
    assert a["gb_per_s"] == pytest.approx(500.0)
    assert a["tflop_per_s"] == pytest.approx(1.0)
    assert a["ideal_ms"] == pytest.approx(2.0)
    assert a["measured_over_ideal"] == pytest.approx(1.0)
    assert a["pct_peak_bw"] == pytest.approx(50.0)
    assert a["pct_peak_flops"] == pytest.approx(100.0)


def test_achieved_without_peak_has_null_percentages():
    a = achieved(Cost(1e9, 1e9), 1.0, None)
    assert a["gb_per_s"] == pytest.approx(1000.0)
    assert a["pct_peak_bw"] is None and a["pct_peak_flops"] is None
    assert a["ideal_ms"] is None and a["measured_over_ideal"] is None


def test_assert_close_passes_rounding_and_catches_wrong_tile():
    ref = np.linspace(-4, 4, 4096, dtype=np.float32)
    stats = assert_close(jnp.asarray(ref).astype(jnp.bfloat16), ref)  # bf16 rounding only
    assert 0 < stats["max_abs"] < 0.02 and stats["ref_max_abs"] == pytest.approx(4.0)
    bad = ref.copy()
    bad[1024:2048] = 0
    with pytest.raises(AssertionError, match="max_abs"):
        assert_close(bad, ref)


def test_pad_rows():
    p, m = pad_rows(jnp.ones((10, 4)), 16)
    assert p.shape == (16, 4) and m == 10 and float(p[10:].sum()) == 0
    p2, m2 = pad_rows(jnp.ones((16, 4)), 16)
    assert p2.shape == (16, 4) and m2 == 16


def test_bench_divides_by_reps_and_excludes_first_call():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        time.sleep(0.2 if calls["n"] == 1 else 0.001)
        return jnp.zeros(())

    r = bench(fn, iters=10, reps=2)
    assert r["first_call_ms"] >= 200
    assert 0.4 <= r["p50"] <= 2.0  # ~1 ms per call / 2 reps
    assert r["n"] == 10 and r["reps"] == 2
    assert calls["n"] == 1 + 5 + 10  # first call, 5 warmup, 10 timed


def test_sweep_records_failures_and_continues():
    def make(c):
        if c["b"] == 2:
            raise ValueError("block too big\nmore")
        if c["b"] == 3:
            def fails_on_call():
                raise RuntimeError("compile failed: VMEM")
            return fails_on_call
        return lambda: jnp.zeros(())

    out = sweep([{"b": 1}, {"b": 2}, {"b": 3}, {"b": 4}], make, iters=3)
    assert [r["status"] for r in out] == ["ok", "failed", "failed", "ok"]
    assert out[1]["error"] == "ValueError: block too big"
    assert out[2]["error"] == "RuntimeError: compile failed: VMEM"
    assert out[0]["config"] == {"b": 1} and out[0]["timing"]["n"] == 3


def test_sweep_checks_output_before_timing():
    # A config that returns wrong numbers must be recorded as "wrong", never
    # timed: a fast wrong kernel is not a result (and on the 3080 we've seen
    # silently corrupted outputs from faulty VRAM, see lab1 NOTES).
    def make(c):
        return lambda: jnp.full((4,), float(c["v"]))

    def check(out):
        assert_close(out, jnp.ones((4,)))

    out = sweep([{"v": 1}, {"v": 5}], make, iters=3, check=check)
    assert [r["status"] for r in out] == ["ok", "wrong"]
    assert "max_abs" in out[1]["error"] and "timing" not in out[1]
