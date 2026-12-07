import json

import numpy as np

from bench import parity
from fixtures import Fixture, make_noise, save_fixtures


def _setup(tmp_path, offset):
    fx = [Fixture(id=f"f{i:02d}", obs={"prompt": "x", "i": np.array(i)}, noise=make_noise(i, 4),
                  model_actions=np.full((4, 32), i, np.float32)) for i in range(2)]
    save_fixtures(tmp_path / "fx", fx, {"config": "tiny"})
    floor = tmp_path / "floor.json"
    floor.write_text(json.dumps({"results": {"worst_max_abs": 0.01, "worst_rel_l2": 0.01}}))
    by_noise = {f.noise.tobytes(): f.model_actions for f in fx}

    class FakeEngine:
        class preprocessor:
            @staticmethod
            def inputs(obs):
                return obs

        @classmethod
        def load(cls, name):
            return cls()

        def model_actions(self, inp, noise, num_steps=10):
            return by_noise[np.asarray(noise).tobytes()] + offset

    return FakeEngine, floor


def _run(tmp_path, monkeypatch, offset):
    fake, floor = _setup(tmp_path, offset)
    monkeypatch.setattr(parity, "Pi05Engine", fake)
    code, path = parity.run(["--config", "tiny", "--fixtures", str(tmp_path / "fx"), "--floor", str(floor),
                             "--label", "t"], results_root=tmp_path / "results")
    return code, json.loads(path.read_text())


def test_parity_fails_above_floor(tmp_path, monkeypatch):
    code, data = _run(tmp_path, monkeypatch, offset=1.0)
    assert code == 1 and data["results"]["passed"] is False
    assert data["results"]["tolerance"] == {"max_abs": 0.01, "rel_l2": 0.01}


def test_parity_passes_on_exact(tmp_path, monkeypatch):
    code, data = _run(tmp_path, monkeypatch, offset=0.0)
    assert code == 0 and data["results"]["passed"] is True and data["results"]["worst_max_abs"] == 0.0
