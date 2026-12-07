import json

import numpy as np
import pytest

from bench import bench_engine
from benchlib import stage_split
from fixtures import Fixture
from tests.test_engine import tiny_engine


def test_bench_writes_expected_keys(tmp_path):
    fixtures = [Fixture(id=f"f{i:02d}", obs={"seed": i}, noise=np.zeros((4, 32), np.float32)) for i in range(2)]
    path = bench_engine.run(tiny_engine(), fixtures, iters=3, label="t", results_root=tmp_path, load_ms=1.5)
    data = json.loads(path.read_text())
    r = data["results"]
    assert path.name == "cpu-tiny-t.json" and path.parent.name == "phase3"
    assert set(r["device"]) == {"num_steps_10", "num_steps_1", "stage_split", "first_call_ms", "fixture"}
    assert r["device"]["num_steps_10"]["n"] == 3 and r["end_to_end"]["n"] == 3
    assert set(r) >= {"device", "end_to_end", "peak_memory_bytes", "ideal", "load_ms"}
    assert r["ideal"]["measured_over_ideal"] is None and r["ideal"]["total_ms"] is None  # CPU: no roofline entry
    exp = stage_split(r["device"]["num_steps_1"]["p50"], r["device"]["num_steps_10"]["p50"])
    assert r["device"]["stage_split"] == pytest.approx(exp)
    assert data["metadata"]["config"] == "tiny" and data["metadata"]["label"] == "t"


def test_ideal_for_v5e():
    ideal = bench_engine.ideal_for("TPU v5 lite", "pi05_libero", total_p50_ms=62.0)
    assert ideal == {"prefix_ms": 23.0, "suffix_total_ms": 8.0, "total_ms": 31.0, "measured_over_ideal": 2.0}


def test_ideal_is_none_for_configs_without_an_estimate():
    # Spec §4.2's ideal times are for pi05_libero; droid's 15-token suffix has no estimate yet.
    assert bench_engine.ideal_for("TPU v5 lite", "pi05_droid", total_p50_ms=62.0)["total_ms"] is None


def test_bench_records_variant(tmp_path):
    from models.pi05.options import VARIANTS

    fixtures = [Fixture(id="f00", obs={"seed": 0}, noise=np.zeros((4, 32), np.float32))]
    eng = tiny_engine().with_options(VARIANTS["e0"])
    path = bench_engine.run(eng, fixtures, iters=2, label="t", results_root=tmp_path)
    assert json.loads(path.read_text())["metadata"]["variant"] == "e0"


def test_bench_main_passes_variant(tmp_path, monkeypatch):
    from fixtures import save_fixtures
    from models.pi05.options import VARIANTS

    save_fixtures(tmp_path / "fx", [Fixture(id="f00", obs={"seed": 0}, noise=np.zeros((4, 32), np.float32))], {})
    seen = []

    class FakeEngine:
        @staticmethod
        def load(name, options=None):
            seen.append(options)
            return tiny_engine().with_options(options)

    monkeypatch.setattr(bench_engine, "Pi05Engine", FakeEngine)
    bench_engine.main(["--config", "tiny", "--fixtures", str(tmp_path / "fx"), "--iters", "2", "--variant",
                       "siglip_batched", "--label", "t"], results_root=tmp_path / "r")
    assert seen == [VARIANTS["siglip_batched"]]
