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
    assert set(r["device"]) == {"num_steps_10", "num_steps_1", "stage_split", "first_call_after_warmup_ms",
                                "fixture", "bucket"}
    assert r["device"]["num_steps_10"]["n"] == 3 and r["end_to_end"]["n"] == 3
    assert set(r) >= {"device", "end_to_end", "peak_memory_bytes", "ideal", "load_ms", "warmup_ms", "per_bucket"}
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


def _count_traces(monkeypatch) -> list:
    from models.pi05 import model as model_mod

    traces = []
    real = model_mod.sample_actions

    def counting(*args, **kwargs):
        traces.append((kwargs["num_steps"], args[2].tokens.shape[-1]))  # runs only while tracing
        return real(*args, **kwargs)

    monkeypatch.setattr(model_mod, "sample_actions", counting)
    return traces


def test_bench_warms_up_every_bucket_before_timing(tmp_path, monkeypatch):
    traces = _count_traces(monkeypatch)
    eng = tiny_engine()  # e3; the stub preprocessor gives 5 real tokens -> bucket 8
    real_warmup = eng.warmup
    after_warmup = []

    def warmup(*args, **kwargs):
        ms = real_warmup(*args, **kwargs)
        after_warmup.append(len(traces))
        return ms

    eng.warmup = warmup
    fixtures = [Fixture(id="f00", obs={"seed": 0}, noise=np.zeros((4, 32), np.float32))]
    path = bench_engine.run(eng, fixtures, iters=2, label="t", results_root=tmp_path)
    r = json.loads(path.read_text())["results"]
    # Every compile happened inside warmup: 3 buckets x 2 step counts, nothing traced after it.
    assert after_warmup == [6] and len(traces) == 6
    assert sorted(traces) == [(n, b) for n in (1, 10) for b in (4, 8, 12)]
    assert r["warmup_ms"] > 0 and r["device"]["bucket"] == 8
    assert [e["bucket"] for e in r["per_bucket"]] == [8, 12]  # every bucket >= the fixture's
    assert all(e["num_steps_10"]["n"] == 2 for e in r["per_bucket"])


def test_bench_e2_has_no_per_bucket(tmp_path):
    from models.pi05.options import VARIANTS

    fixtures = [Fixture(id="f00", obs={"seed": 0}, noise=np.zeros((4, 32), np.float32))]
    path = bench_engine.run(tiny_engine().with_options(VARIANTS["e2"]), fixtures, iters=2, label="t",
                            results_root=tmp_path)
    r = json.loads(path.read_text())["results"]
    assert r["per_bucket"] is None and r["device"]["bucket"] is None


def test_bench_default_variant_is_e9(tmp_path, monkeypatch):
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
    path = bench_engine.main(["--config", "tiny", "--fixtures", str(tmp_path / "fx"), "--iters", "2"],
                             results_root=tmp_path / "r")
    assert seen == [VARIANTS["e9"]] and path.name == "cpu-tiny-e9.json"
