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

        loaded_with = []

        @classmethod
        def load(cls, name, options=None):
            cls.loaded_with.append(options)
            return cls()

        bucket_by_i = {0: 32, 1: 64}  # what the real engine's bucket_for would return, per fixture

        def bucket_for(self, inp):
            return self.bucket_by_i[int(inp["i"])]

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


def test_parity_variant_reaches_engine_and_metadata(tmp_path, monkeypatch):
    from models.pi05.options import VARIANTS

    fake, floor = _setup(tmp_path, 0.0)
    monkeypatch.setattr(parity, "Pi05Engine", fake)
    _, path = parity.run(["--config", "tiny", "--fixtures", str(tmp_path / "fx"), "--floor", str(floor),
                          "--label", "t", "--variant", "e0"], results_root=tmp_path / "results")
    assert fake.loaded_with == [VARIANTS["e0"]]
    assert json.loads(path.read_text())["metadata"]["variant"] == "e0"


def test_parity_default_variant_is_e9(tmp_path, monkeypatch):
    code, data = _run(tmp_path, monkeypatch, offset=0.0)
    assert data["metadata"]["variant"] == "e9"
    assert data["metadata"]["buckets_used"] == [32, 64]


def test_parity_buckets_used_is_none_without_buckets(tmp_path, monkeypatch):
    fake, floor = _setup(tmp_path, 0.0)
    fake.bucket_by_i = {0: None, 1: None}  # bucket_for returns None when options don't bucket
    monkeypatch.setattr(parity, "Pi05Engine", fake)
    _, path = parity.run(["--config", "tiny", "--fixtures", str(tmp_path / "fx"), "--floor", str(floor),
                          "--label", "t", "--variant", "e2"], results_root=tmp_path / "results")
    assert json.loads(path.read_text())["metadata"]["buckets_used"] is None
