"""E3: prompt-length buckets. Host-side helpers that pick a bucket and trim the padding."""

import dataclasses

import numpy as np
import pytest

from models.pi05.buckets import pick_bucket, real_length, trim_to_bucket
from models.pi05.config import get_config
from parity_data import ModelInputs


def _inputs(n_real: int, length: int = 12) -> ModelInputs:
    rng = np.random.default_rng(0)
    tokens = np.zeros(length, np.int32)
    tokens[:n_real] = rng.integers(1, 300, n_real)
    return ModelInputs(
        images=rng.standard_normal((3, 28, 28, 3)).astype(np.float32),
        image_masks=np.array([True, True, False]),
        tokens=tokens,
        token_mask=np.arange(length) < n_real,
        state=rng.standard_normal(32).astype(np.float32),
    )


def test_pick_bucket_boundaries():
    b = (32, 64, 128, 200)
    ns = (1, 14, 32, 33, 57, 64, 65, 128, 129, 200)
    assert [pick_bucket(n, b) for n in ns] == [32, 32, 32, 64, 64, 64, 128, 128, 200, 200]
    for bad in (0, 201):
        with pytest.raises(ValueError):
            pick_bucket(bad, b)


def test_real_length_and_gaps():
    assert real_length(np.array([True] * 5 + [False] * 7)) == 5
    assert real_length(np.array([True] * 12)) == 12
    with pytest.raises(ValueError, match="padding"):
        real_length(np.array([True, False, True] + [False] * 9))


def test_trim_keeps_real_tokens_and_other_fields():
    mi = _inputs(5)
    out = trim_to_bucket(mi, 8)
    assert out.tokens.shape == (8,) and out.token_mask.shape == (8,)
    np.testing.assert_array_equal(out.tokens[:5], mi.tokens[:5])
    np.testing.assert_array_equal(out.token_mask, np.arange(8) < 5)
    np.testing.assert_array_equal(out.images, mi.images)
    np.testing.assert_array_equal(out.image_masks, mi.image_masks)
    np.testing.assert_array_equal(out.state, mi.state)
    assert mi.tokens.shape == (12,)  # the caller's inputs are not modified


def test_trim_refuses_to_drop_real_tokens():
    with pytest.raises(ValueError):
        trim_to_bucket(_inputs(10), 8)


@pytest.mark.parametrize("buckets", [(), (8, 4, 12), (4, 4, 12), (4, 8), (0, 12), (4, 8, 16)])
def test_token_buckets_validated(buckets):
    with pytest.raises(ValueError, match="token_buckets"):
        dataclasses.replace(get_config("tiny"), token_buckets=buckets)


def test_config_bucket_defaults():
    assert get_config("pi05_libero").token_buckets == (32, 64, 128, 200)
    assert get_config("pi05_droid").token_buckets == (32, 64, 128, 200)
    assert get_config("tiny").token_buckets == (4, 8, 12)
