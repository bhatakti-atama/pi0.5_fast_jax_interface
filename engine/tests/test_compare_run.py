import json

from tools import compare_run
from tools.showcase import device_result
from tests.test_showcase import RESULTS


def _fake_sweep(root, device_kind, p50s):
    variants = {k: {"passed": True, "num_steps_10": {"p50": v}} for k, v in p50s.items()}
    path = root / "phase3" / f"x-pi05_libero-reproduce-sweep.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"metadata": {"device_kind": device_kind, "config": "pi05_libero"},
                                "results": {"variants": variants, "baseline_spread_ms": 0.01}}))
    return path


P50S = {"e0": 43.2, "e2": 34.3, "e3": 30.5, "e9": 26.8, "e0_repeat": 43.21}


def test_compare_run_matches_on_v5e(tmp_path, capsys):
    _fake_sweep(tmp_path, "TPU v5 lite", P50S)
    compare_run.main(["--runs", str(tmp_path), "--results", str(RESULTS)])
    out = capsys.readouterr().out
    committed = device_result(RESULTS, "phase3", "pi05_libero", "e9")["num_steps_10"]["p50"]
    assert f"{committed:.2f}" in out and "26.80" in out and "not comparable" not in out
    assert "1.61×" in out  # e9 vs e0 within the run: 43.2 / 26.8


def test_compare_run_flags_other_tpu(tmp_path, capsys):
    _fake_sweep(tmp_path, "TPU v6 lite", P50S)
    compare_run.main(["--runs", str(tmp_path), "--results", str(RESULTS)])
    out = capsys.readouterr().out
    assert "not comparable" in out and "TPU v6 lite" in out and "1.61×" in out
