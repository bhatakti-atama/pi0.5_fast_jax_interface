import gzip
import json

import pytest

from bench import step_breakdown

# A tiny TPU-style trace: one program run (0-100 µs) holding the denoising loop `while.9`,
# whose body `while.7` runs 3 times (the steps). Each step runs two kernels.
_DEVICE, _MODULES, _OPS = 1, 1, 2


def _op(name, ts, dur, **args):
    return {"ph": "X", "pid": _DEVICE, "tid": _OPS, "name": name, "ts": ts, "dur": dur, "args": args}


def _while(name, ts, dur):
    return _op(name, ts, dur, hlo_category="while", bytes_accessed="999999")


def _step_ops(ts):
    return [
        _op("fusion.1", ts, 2, source="/x/gemma.py:59", hlo_category="loop fusion",
            bytes_accessed="1000", model_flops="10", long_name="%fusion.1 = bf16[1024] fusion(...)"),
        _op("fusion.2", ts + 2, 6, source="/x/gemma.py:114", hlo_category="convolution fusion",
            bytes_accessed="6000", model_flops="0", long_name="%fusion.2 = bf16[1,10,1024] fusion(...)"),
    ]


def _base_ops():
    ops = [_while("while.9", 5, 90)]
    for start in (10, 30, 50):
        ops.append(_while("while.7", start, 20))
        ops.extend(_step_ops(start))
    return ops


def _trace(ops, modules=((0, 100),)):
    meta = [
        {"ph": "M", "pid": _DEVICE, "name": "process_name", "args": {"name": "/device:TPU:0"}},
        {"ph": "M", "pid": _DEVICE, "tid": _MODULES, "name": "thread_name", "args": {"name": "XLA Modules"}},
        {"ph": "M", "pid": _DEVICE, "tid": _OPS, "name": "thread_name", "args": {"name": "XLA Ops"}},
    ]
    mods = [{"ph": "X", "pid": _DEVICE, "tid": _MODULES, "name": "jit_fn", "ts": t, "dur": d} for t, d in modules]
    return meta + mods + list(ops)


def _table(ops, num_steps=3):
    modules, device_ops = step_breakdown.device_rows(_trace(ops))
    return step_breakdown.step_table(device_ops, step_breakdown.step_windows(modules, device_ops, num_steps))


def _row(table, source):
    return next(r for r in table["rows"] if r["source"] == source)


def test_step_windows_finds_the_repeated_while():
    modules, ops = step_breakdown.device_rows(_trace(_base_ops()))
    windows = step_breakdown.step_windows(modules, ops, num_steps=3)
    assert [(s, e) for s, e, _ in windows] == [(10, 30), (30, 50), (50, 70)]


def test_step_windows_rejects_wrong_num_steps():
    modules, ops = step_breakdown.device_rows(_trace(_base_ops()))
    with pytest.raises(ValueError) as err:
        step_breakdown.step_windows(modules, ops, num_steps=4)
    assert "while.7" in str(err.value) and "while.9" in str(err.value)


def test_device_rows_rejects_a_trace_without_modules():
    events = [e for e in _trace(_base_ops()) if e.get("args", {}).get("name") != "XLA Modules"]
    with pytest.raises(ValueError, match="needs a TPU trace"):
        step_breakdown.device_rows(events)


def test_step_table_groups_by_source_line():
    t = _table(_base_ops())
    assert t["n_steps"] == 3 and t["ops_per_step"] == 2
    assert t["mb_per_step"] == pytest.approx(0.007)
    top = t["rows"][0]
    assert top["source"] == "gemma.py:114" and top["category"] == "convolution fusion"
    assert top["count_per_step"] == 1
    assert top["ms_per_step"] == pytest.approx(0.006)
    assert top["mb_per_step"] == pytest.approx(0.006)
    assert top["gb_per_s"] == pytest.approx(1.0)
    assert top["pct_of_step_time"] == pytest.approx(75.0)
    assert top["example"].startswith("%fusion.2")


def test_step_table_keeps_ops_without_source():
    ops = _base_ops()
    for o in ops:
        if o["name"] == "fusion.1":
            del o["args"]["source"]
    t = _table(ops)
    assert _row(t, "?")["mb_per_step"] == pytest.approx(0.001)
    assert t["mb_per_step"] == pytest.approx(0.007)


def test_step_table_skips_control_flow_bytes():
    # A while op nested in the first step, wrapping fusion.2 (12-18 µs) with 1 µs of its own.
    ops = _base_ops() + [_op("while.5", 12, 7, hlo_category="while", bytes_accessed=str(10**9))]
    t = _table(ops)
    assert t["mb_per_step"] == pytest.approx(0.007)
    w = next(r for r in t["rows"] if r["category"] == "while")
    assert w["mb_per_step"] == 0
    assert w["ms_per_step"] == pytest.approx(0.001 / 3)


def test_step_table_counts_ops_without_bytes():
    ops = _base_ops()
    for o in ops:
        if o["name"] == "fusion.1":
            del o["args"]["bytes_accessed"]
    t = _table(ops)
    assert t["ops_without_bytes"] == 1
    assert t["mb_per_step"] == pytest.approx(0.006)


def test_step_table_zero_time_row():
    ops = _base_ops()
    for o in ops:
        if o["name"] == "fusion.1":
            o["dur"] = 0
    assert _row(_table(ops), "gemma.py:59")["gb_per_s"] is None


def test_byte_budget_pi05_libero():
    from models.pi05.config import get_config

    b = step_breakdown.byte_budget(get_config("pi05_libero"), prefix_len=544)  # 512 image tokens + bucket 32
    assert b["attention"] == 169_869_312  # q 75_497_472 + kv 18_874_368 + o 75_497_472
    assert b["mlp"] == 452_984_832  # gating 301_989_888 + linear 150_994_944
    assert b["attention"] + b["mlp"] == 622_854_144  # the old "0.62 GB"
    assert b["adarms"] == 233_011_200  # layers 226_492_416 + 221_184, final 6_291_456 + 6_144
    assert b["kv_cache"] == 10_027_008
    assert b["total"] == 865_892_352


def _write_inputs(tmp_path, config="pi05_libero"):
    trace = tmp_path / "t.trace.json.gz"
    with gzip.open(trace, "wt") as f:
        json.dump({"traceEvents": _trace(_base_ops())}, f)
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({
        "metadata": {"device_kind": "TPU v5 lite", "project_commit": "abc", "config": config, "label": "x"},
        "results": {"num_steps_10": {"wall_ms_per_call": 1.0}, "num_steps_1": {"wall_ms_per_call": 0.4}},
    }))
    return trace, summary


def test_run_writes_result_with_source_metadata(tmp_path):
    trace, summary = _write_inputs(tmp_path)
    path = step_breakdown.run(trace, summary, config="pi05_libero", prefix_len=544, num_steps=3, results_root=tmp_path)
    data = json.loads(path.read_text())
    assert path.name == "tpu-v5-lite-pi05_libero-e3-step-breakdown.json"
    meta = data["metadata"]
    assert meta["project_commit"] == "abc" and meta["label"] == "e3-step-breakdown"
    assert "source_trace" in meta and "analysis_commit" in meta
    r = data["results"]
    assert set(r) == {"step", "budget", "budget_ratio", "ideal_ms_per_step", "practical_ms_per_step", "cross_check"}
    assert r["cross_check"]["trace_ms_per_step_from_split"] == pytest.approx(0.6 / 9)
    assert r["budget_ratio"] == pytest.approx(0.007e6 / 865_892_352)
    assert r["ideal_ms_per_step"] == pytest.approx(865_892_352 / 819e9 * 1e3)
    assert r["practical_ms_per_step"] == pytest.approx(865_892_352 / 700e9 * 1e3)


def test_run_rejects_a_summary_for_another_config(tmp_path):
    trace, summary = _write_inputs(tmp_path, config="pi05_droid")
    with pytest.raises(ValueError, match="pi05_droid"):
        step_breakdown.run(trace, summary, config="pi05_libero", prefix_len=544, num_steps=3, results_root=tmp_path)
