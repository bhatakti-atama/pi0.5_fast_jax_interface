import json

import numpy as np

from bench import sweep
from fixtures import Fixture
from models.pi05.options import E0
from tests.test_engine import tiny_engine


def _fixtures():
    eng = tiny_engine().with_options(E0)
    out = []
    for i in range(2):
        noise = np.random.default_rng(i).standard_normal((4, 32)).astype(np.float32)
        obs = {"seed": i}
        out.append(Fixture(id=f"f{i:02d}", obs=obs, noise=noise,
                           model_actions=eng.model_actions(eng.preprocessor.inputs(obs), noise)))
    return out


def test_sweep_runs_each_variant_and_records_spread(tmp_path):
    path = sweep.run(tiny_engine(), _fixtures(), floor={"max_abs": 1.0, "rel_l2": 1.0},
                     variants=["e0", "e2", "e0"], iters=3, label="t", results_root=tmp_path)
    data = json.loads(path.read_text())
    r = data["results"]
    assert path.name == "cpu-tiny-t.json"
    assert list(r["variants"]) == ["e0", "e2", "e0_repeat"]
    assert all(v["passed"] for v in r["variants"].values())
    assert r["variants"]["e0"]["worst_max_abs"] == 0.0  # E0 against its own outputs
    assert set(r["variants"]["e2"]) == {"passed", "worst_max_abs", "worst_rel_l2", "num_steps_10", "num_steps_1",
                                        "stage_split", "first_call_ms", "bucket"}
    assert r["baseline_spread_ms"] >= 0 and r["tolerance"] == {"max_abs": 1.0, "rel_l2": 1.0}
    assert sweep.all_passed(r) is True


def test_sweep_records_a_failing_variant_and_continues(tmp_path):
    path = sweep.run(tiny_engine(), _fixtures(), floor={"max_abs": 0.0, "rel_l2": 0.0},
                     variants=["e0", "siglip_batched"], iters=2, label="t", results_root=tmp_path)
    r = json.loads(path.read_text())["results"]
    assert r["variants"]["e0"]["passed"] is True  # exact match passes a zero floor
    assert "num_steps_10" in r["variants"]["siglip_batched"]  # timed even though parity may fail
    assert sweep.all_passed(r) == r["variants"]["siglip_batched"]["passed"]


def test_sweep_first_call_is_a_compile(tmp_path):
    # Parity must not run first: it would compile the 10-step program, and the "first call"
    # would then time a cached program instead of the compile.
    path = sweep.run(tiny_engine(), _fixtures(), floor={"max_abs": 1.0, "rel_l2": 1.0},
                     variants=["e2"], iters=3, label="t", results_root=tmp_path)
    v = json.loads(path.read_text())["results"]["variants"]["e2"]
    assert v["first_call_ms"]["num_steps_10"] > 10 * v["num_steps_10"]["p50"]


def test_sweep_default_variants_and_spread_key(tmp_path):
    assert sweep.DEFAULT_VARIANTS == ["e3", "e9", "e3"]
    path = sweep.run(tiny_engine(), _fixtures(), floor={"max_abs": 1.0, "rel_l2": 1.0},
                     variants=["e2", "e3", "e2"], iters=2, label="t", results_root=tmp_path)
    r = json.loads(path.read_text())["results"]
    assert list(r["variants"]) == ["e2", "e3", "e2_repeat"]
    assert r["baseline_spread_ms"] >= 0
    assert r["variants"]["e3"]["bucket"] == 8  # the stub's 5 real tokens; tiny buckets (4, 8, 12)
    assert r["variants"]["e2"]["bucket"] is None


def test_sweep_rejects_unknown_variant_before_loading(tmp_path, monkeypatch):
    import pytest

    loaded = []

    class FakeEngine:
        @staticmethod
        def load(*a, **k):
            loaded.append(a)
            raise AssertionError("must not load")

    monkeypatch.setattr(sweep, "Pi05Engine", FakeEngine)
    with pytest.raises(SystemExit):
        sweep.main(["--config", "tiny", "--fixtures", str(tmp_path), "--floor", str(tmp_path / "f.json"),
                    "--variants", "e99"], results_root=tmp_path)
    assert loaded == []
