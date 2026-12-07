import numpy as np

import make_fixtures
from fixtures import Fixture, load_fixtures, make_noise, save_fixtures


class _FakePolicy:
    def infer(self, obs, noise):
        return {"actions": np.zeros((noise.shape[0], 7))}


def test_inputs_from_reuses_obs_and_noise(tmp_path, monkeypatch):
    src = tmp_path / "src"
    fx = [
        Fixture(id=f"f{i:02d}", obs={"observation/state": np.full(8, i, np.float32), "prompt": f"task {i}"},
                noise=make_noise(100 + i, 10))
        for i in range(2)
    ]
    save_fixtures(src, fx, {"config": "pi05_libero"})
    monkeypatch.setattr(make_fixtures.openpi_runner, "load_policy", lambda name: _FakePolicy())
    monkeypatch.setattr(make_fixtures.openpi_runner, "model_space_actions",
                        lambda policy, obs, noise: np.zeros((10, 32), np.float32))
    monkeypatch.setattr(make_fixtures, "libero_frames", lambda **kw: (_ for _ in ()).throw(AssertionError("must not rebuild frames")))

    out = make_fixtures.main(["--config", "pi05_libero", "--device-label", "cpu", "--inputs-from", str(src)],
                             results_root=tmp_path / "results")
    got, _ = load_fixtures(out)
    assert [f.id for f in got] == ["f00", "f01"]
    for a, b in zip(got, fx):
        assert np.array_equal(a.noise, b.noise)
        assert a.obs["prompt"] == b.obs["prompt"] and np.array_equal(a.obs["observation/state"], b.obs["observation/state"])
