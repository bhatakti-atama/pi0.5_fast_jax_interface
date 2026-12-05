import gzip
import json

import pytest

from trace_summary import kernel_family, load_trace_events, summarize


def _meta(pid, name):
    return {"ph": "M", "name": "process_name", "pid": pid, "args": {"name": name}}


def _x(pid, name, ts, dur):
    return {"ph": "X", "pid": pid, "tid": 1, "name": name, "ts": ts, "dur": dur}


EVENTS = [
    _meta(1, "/device:GPU:0"),
    _meta(7, "/host:CPU"),
    # two inference spans on the host, 100 µs each
    _x(7, "infer_0", 0, 100),
    _x(7, "infer_1", 200, 100),
    # call 0: kernels busy 0-30 and 50-90 (overlap 20-30 counted once) -> busy 70, idle 30
    _x(1, "gemm_fusion_1", 0, 30),
    _x(1, "gemm_fusion_2", 20, 10),
    _x(1, "loop_add_fusion_3", 50, 40),
    # call 1: one kernel 200-250 -> busy 50, idle 50
    _x(1, "gemm_fusion.7", 200, 50),
    # outside any span: ignored
    _x(1, "loop_add_fusion_9", 500, 999),
]


def test_kernel_family_strips_numeric_suffixes():
    assert kernel_family("loop_add_fusion_3") == "loop_add_fusion"
    assert kernel_family("gemm_fusion.7") == "gemm_fusion"
    assert kernel_family("sm80_xmma_gemm_bf16") == "sm80_xmma_gemm_bf16"


def test_summarize_busy_idle_and_counts():
    s = summarize(EVENTS)
    assert s["n_calls"] == 2
    assert s["wall_ms_per_call"] == pytest.approx(0.1)
    assert s["busy_ms_per_call"] == pytest.approx((70 + 50) / 2 / 1000)
    assert s["idle_ms_per_call"] == pytest.approx((30 + 50) / 2 / 1000)
    assert s["kernels_per_call"] == pytest.approx(2.0)


def test_summarize_top_kernels_grouped_and_sorted():
    top = summarize(EVENTS)["top_kernels"]
    assert [t["family"] for t in top] == ["gemm_fusion", "loop_add_fusion"]
    assert top[0]["ms_per_call"] == pytest.approx((30 + 10 + 50) / 2 / 1000)
    assert top[0]["count_per_call"] == pytest.approx(1.5)
    assert sum(t["pct_of_kernel_time"] for t in top) == pytest.approx(100.0)


def test_summarize_without_spans_raises():
    with pytest.raises(ValueError):
        summarize([_meta(1, "/device:GPU:0"), _x(1, "k", 0, 1)])


def test_load_trace_events_reads_gzip(tmp_path):
    p = tmp_path / "t.trace.json.gz"
    with gzip.open(p, "wt") as f:
        json.dump({"traceEvents": EVENTS}, f)
    assert len(load_trace_events(p)) == len(EVENTS)


def _thread(pid, tid, name):
    return {"ph": "M", "name": "thread_name", "pid": pid, "tid": tid, "args": {"name": name}}


def _xt(pid, tid, name, ts, dur):
    return {"ph": "X", "pid": pid, "tid": tid, "name": name, "ts": ts, "dur": dur}


# TPU traces: device timestamps use the TPU's own clock (not aligned with the host),
# each compiled-program run is one event on the "XLA Modules" thread, and ops on the
# "XLA Ops" thread can nest (a `while` op contains its body's ops).
TPU_EVENTS = [
    _meta(2, "/device:TPU:0"),
    _meta(7, "/host:CPU"),
    _thread(2, 10, "XLA Modules"),
    _thread(2, 11, "XLA Ops"),
    # host spans on a different clock: must not be used to pick TPU ops
    _x(7, "infer_0", 900_000, 100),
    _x(7, "infer_1", 900_200, 100),
    # one module run per inference
    _xt(2, 10, "jit_sample", 0, 100),
    _xt(2, 10, "jit_sample", 200, 100),
    # call 0: while 0-80 contains fusion 10-40 and convolution 40-70; copy 85-95
    #   own (exclusive) time: while 20, fusion 30, convolution 30, copy 10
    #   busy = [0,80] + [85,95] = 90, idle 10
    _xt(2, 11, "while.1", 0, 80),
    _xt(2, 11, "fusion.2", 10, 30),
    _xt(2, 11, "convolution.3", 40, 30),
    _xt(2, 11, "copy.4", 85, 10),
    # call 1: one fusion -> busy 50, idle 50
    _xt(2, 11, "fusion.5", 200, 50),
    # outside any module run: ignored
    _xt(2, 11, "fusion.6", 500, 999),
]


def test_summarize_tpu_uses_device_module_spans():
    s = summarize(TPU_EVENTS)
    assert s["span_source"] == "device XLA Modules"
    assert s["n_calls"] == 2
    assert s["wall_ms_per_call"] == pytest.approx(0.1)
    assert s["busy_ms_per_call"] == pytest.approx((90 + 50) / 2 / 1000)
    assert s["idle_ms_per_call"] == pytest.approx((10 + 50) / 2 / 1000)
    assert s["kernels_per_call"] == pytest.approx(2.5)


def test_summarize_tpu_counts_nested_ops_once():
    top = summarize(TPU_EVENTS)["top_kernels"]
    by_family = {t["family"]: t["ms_per_call"] for t in top}
    assert [t["family"] for t in top] == ["fusion", "convolution", "while", "copy"]
    assert by_family["fusion"] == pytest.approx((30 + 50) / 2 / 1000)
    assert by_family["while"] == pytest.approx(20 / 2 / 1000)
    assert sum(t["pct_of_kernel_time"] for t in top) == pytest.approx(100.0)


def test_summarize_gpu_reports_host_span_source():
    assert summarize(EVENTS)["span_source"] == "host annotations"
