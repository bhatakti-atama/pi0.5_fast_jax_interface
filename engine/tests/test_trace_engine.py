import json

import numpy as np
import pytest

from bench import trace_engine
from fixtures import Fixture
from tests.test_engine import tiny_engine


def test_slice_totals_sums_only_slice_families():
    summary = {"top_kernels": [
        {"family": "fusion", "ms_per_call": 30.0, "pct_of_kernel_time": 60.0},
        {"family": "dynamic-slice_bitcast_fusion", "ms_per_call": 11.0, "pct_of_kernel_time": 22.0},
        {"family": "dynamic-slice_reduce_fusion", "ms_per_call": 0.5, "pct_of_kernel_time": 1.0},
    ]}
    t = trace_engine.slice_totals(summary)
    assert t["ms_per_call"] == pytest.approx(11.5) and t["pct_of_kernel_time"] == pytest.approx(23.0)
    assert t["families"] == ["dynamic-slice_bitcast_fusion", "dynamic-slice_reduce_fusion"]


def test_trace_writes_summary_and_traces(tmp_path):
    # CPU: no "XLA Modules" rows, so the summary falls back to the infer_i host spans.
    fixtures = [Fixture(id="f00", obs={"seed": 0}, noise=np.zeros((4, 32), np.float32))]
    path = trace_engine.run(tiny_engine(), fixtures, label="t", results_root=tmp_path)
    data = json.loads(path.read_text())
    r = data["results"]
    assert path.name == "cpu-tiny-t.json"
    assert set(r) == {"num_steps_10", "num_steps_1", "dynamic_slice", "fixture"}
    assert r["num_steps_10"]["n_calls"] == 5 and r["num_steps_1"]["n_calls"] == 5
    assert set(r["dynamic_slice"]) == {"num_steps_10", "num_steps_1", "per_step_ms", "prefix_ms"}
    assert len(list((tmp_path / "phase3" / "traces").glob("*/plugins/profile/*/*.trace.json.gz"))) == 2
    assert data["metadata"]["label"] == "t"


def test_trace_defaults_are_e9(tmp_path, monkeypatch):
    from models.pi05.options import VARIANTS

    seen = {}

    class FakeEngine:
        @staticmethod
        def load(name, options=None):
            seen["options"] = options
            return "engine"

    monkeypatch.setattr(trace_engine, "Pi05Engine", FakeEngine)
    monkeypatch.setattr(trace_engine, "load_fixtures", lambda path: ([], {}))
    monkeypatch.setattr(trace_engine, "run", lambda engine, fixtures, label, results_root: label)
    assert trace_engine.main(["--fixtures", str(tmp_path)]) == "e9-trace-summary"
    assert seen["options"] == VARIANTS["e9"]
