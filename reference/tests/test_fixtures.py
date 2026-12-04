import numpy as np
import pytest

from fixtures import Fixture, load_fixtures, make_noise, model_actions_by_id, save_fixtures


def _fx(i, with_out=True):
    obs = {"observation/image": np.zeros((224, 224, 3), np.uint8),
           "observation/state": np.arange(8, dtype=np.float64), "prompt": "pick up the bowl"}
    out = np.full((10, 32), i, np.float32) if with_out else None
    return Fixture(id=f"f{i:02d}", obs=obs, noise=make_noise(i, 10), model_actions=out, actions=None)

def test_make_noise_deterministic_and_distinct():
    assert np.array_equal(make_noise(3, 10), make_noise(3, 10))
    assert not np.array_equal(make_noise(3, 10), make_noise(4, 10))
    assert make_noise(0, 15).shape == (15, 32) and make_noise(0, 15).dtype == np.float32

def test_roundtrip_preserves_everything(tmp_path):
    save_fixtures(tmp_path, [_fx(0), _fx(1)], {"config": "pi05_libero"})
    fx, meta = load_fixtures(tmp_path)
    assert [f.id for f in fx] == ["f00", "f01"] and meta["config"] == "pi05_libero"
    p = fx[1].obs["prompt"]
    assert isinstance(p, str) and p == "pick up the bowl"
    assert fx[1].obs["observation/image"].dtype == np.uint8
    assert np.array_equal(fx[1].noise, make_noise(1, 10))
    assert np.array_equal(fx[1].model_actions, np.full((10, 32), 1, np.float32))
    assert fx[1].actions is None

def test_model_actions_by_id_requires_outputs():
    with pytest.raises(ValueError): model_actions_by_id([_fx(0, with_out=False)])
