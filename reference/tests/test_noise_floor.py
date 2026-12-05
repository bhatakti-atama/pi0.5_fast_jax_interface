import json

import numpy as np
import pytest

import noise_floor
from fixtures import Fixture, make_noise, save_fixtures


def _dir(path, offset, noise_seed_f00=0):
    obs = {"observation/state": np.arange(8.0), "prompt": "pick up the bowl"}
    fx = [
        Fixture(id="f00", obs=obs, noise=make_noise(noise_seed_f00, 10), model_actions=np.zeros((10, 32), np.float32) + offset),
        Fixture(id="f01", obs=obs, noise=make_noise(1, 10), model_actions=np.ones((10, 32), np.float32)),
    ]
    save_fixtures(path, fx, {"config": "pi05_libero"})
    return path


def test_noise_floor_reports_known_difference(tmp_path):
    a = _dir(tmp_path / "a", offset=0.25)
    b = _dir(tmp_path / "b", offset=0.0)
    out = noise_floor.main(["--a", str(a), "--b", str(b), "--label", "x-vs-y"], results_root=tmp_path / "results")
    data = json.loads(out.read_text())
    assert out.name == "noise-floor-pi05_libero-x-vs-y.json"
    assert data["results"]["worst_max_abs"] == pytest.approx(0.25)


def test_noise_floor_rejects_mismatched_noise(tmp_path):
    a = _dir(tmp_path / "a", offset=0.0)
    b = _dir(tmp_path / "b", offset=0.0, noise_seed_f00=99)
    with pytest.raises(ValueError):
        noise_floor.main(["--a", str(a), "--b", str(b), "--label", "x"], results_root=tmp_path / "results")
