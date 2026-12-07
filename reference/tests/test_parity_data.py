import numpy as np
import pytest

from parity_data import ModelInputs, load_activations, load_model_inputs, save_activations, save_model_inputs


def _mi(seed):
    r = np.random.default_rng(seed)
    return ModelInputs(
        images=r.uniform(-1, 1, (3, 224, 224, 3)).astype(np.float32),
        image_masks=np.array([True, True, False]),
        tokens=r.integers(0, 257152, 200).astype(np.int32),
        token_mask=np.arange(200) < 17,
        state=r.standard_normal(32).astype(np.float32),
    )


def test_model_inputs_roundtrip(tmp_path):
    src = {"f01": _mi(1), "f00": _mi(0)}
    save_model_inputs(tmp_path, src)
    got = load_model_inputs(tmp_path)
    assert list(got) == ["f01", "f00"]  # saved order kept
    for k in src:
        for field in ("images", "image_masks", "tokens", "token_mask", "state"):
            a, b = getattr(src[k], field), getattr(got[k], field)
            assert a.dtype == b.dtype and np.array_equal(a, b), field


def test_activations_roundtrip(tmp_path):
    acts = {"v_t1": np.ones((10, 32), np.float32), "prefix_mask": np.array([True, False])}
    save_activations(tmp_path / "f00.npz", acts)
    got = load_activations(tmp_path / "f00.npz")
    assert set(got) == set(acts)
    assert got["prefix_mask"].dtype == np.bool_ and np.array_equal(got["v_t1"], acts["v_t1"])


def test_load_model_inputs_rejects_wrong_shape(tmp_path):
    mi = _mi(0)
    bad = ModelInputs(mi.images, mi.image_masks, mi.tokens[:199], mi.token_mask, mi.state)
    save_model_inputs(tmp_path, {"f00": bad})
    with pytest.raises(ValueError, match="tokens"):
        load_model_inputs(tmp_path)
