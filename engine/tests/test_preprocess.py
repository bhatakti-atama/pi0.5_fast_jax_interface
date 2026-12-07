"""Engine preprocessing vs openpi's host transforms. Needs the tokenizer and norm stats (no weights)."""

import numpy as np
import pytest

from fixtures import load_fixtures
from models.pi05.config import get_config
from models.pi05.preprocess import load_preprocessor
from tests.helpers import FIXTURES_ROOT, need

pytestmark = pytest.mark.checkpoint
CONFIGS = ["pi05_libero", "pi05_droid"]


@pytest.fixture(scope="module", params=CONFIGS)
def setup(request):
    name = request.param
    fixtures, _ = load_fixtures(need(FIXTURES_ROOT / name / "tpu"))
    return name, load_preprocessor(get_config(name)), fixtures


def test_inputs_match_openpi_all_fixtures(setup):
    from parity_data import load_model_inputs
    name, pre, fixtures = setup
    ref = load_model_inputs(need(FIXTURES_ROOT / name / "model_inputs"))
    for f in fixtures:
        got, want = pre.inputs(f.obs), ref[f.id]
        assert np.array_equal(got.tokens, want.tokens), f.id
        assert np.array_equal(got.token_mask, want.token_mask), f.id
        assert np.array_equal(got.image_masks, want.image_masks), f.id
        np.testing.assert_allclose(got.images, want.images, atol=1e-6, err_msg=f.id)
        np.testing.assert_allclose(got.state, want.state, atol=1e-6, err_msg=f.id)
        assert got.tokens.dtype == np.int32 and got.state.dtype == np.float32


def test_outputs_match_openpi(setup):
    # Post-processing runs on the host (numpy), so any device's fixtures check it.
    _, pre, fixtures = setup
    for f in fixtures:
        np.testing.assert_allclose(pre.outputs(f.model_actions), f.actions, atol=1e-5, err_msg=f.id)


def test_long_prompt_truncates_like_openpi(setup):
    _, pre, fixtures = setup
    mi = pre.inputs({**fixtures[0].obs, "prompt": "pick " * 300})
    assert mi.tokens.shape == (200,) and bool(mi.token_mask.all())


def test_float_and_chw_images_equal_uint8(setup):
    name, pre, fixtures = setup
    key = "observation/image" if name == "pi05_libero" else "observation/exterior_image_1_left"
    obs = fixtures[0].obs
    base = pre.inputs(obs).images
    as_float = pre.inputs({**obs, key: obs[key].astype(np.float32) / 255.0}).images
    as_chw = pre.inputs({**obs, key: np.transpose(obs[key], (2, 0, 1))}).images
    # float → uint8 goes through (255 * x).astype(uint8), which can floor a value down by one level
    np.testing.assert_allclose(as_float, base, atol=2.0 / 255 + 1e-6)
    np.testing.assert_array_equal(as_chw, base)


def test_resize_with_pad_matches_openpi():
    pre = load_preprocessor(get_config("pi05_libero"))
    case = np.load(need(FIXTURES_ROOT / "pi05_libero" / "resize_case.npz"))
    fixtures, _ = load_fixtures(need(FIXTURES_ROOT / "pi05_libero" / "tpu"))
    mi = pre.inputs({**fixtures[0].obs, "observation/image": case["raw"]})
    np.testing.assert_allclose(mi.images[0], case["model"], atol=1e-6)


def test_droid_scalar_gripper():
    pre = load_preprocessor(get_config("pi05_droid"))
    fixtures, _ = load_fixtures(need(FIXTURES_ROOT / "pi05_droid" / "tpu"))
    obs = fixtures[0].obs
    g = np.asarray(obs["observation/gripper_position"]).reshape(-1)
    a = pre.inputs({**obs, "observation/gripper_position": g[:1]})
    b = pre.inputs({**obs, "observation/gripper_position": g[0]})
    assert np.array_equal(a.state, b.state) and np.array_equal(a.tokens, b.tokens)


def test_bytes_prompt_equals_str_prompt(setup):
    # openpi's DroidInputs decodes bytes prompts (e.g. replayed RLDS data); so must we.
    _, pre, fixtures = setup
    obs = fixtures[0].obs
    a = pre.inputs({**obs, "prompt": "pick up the cup"})
    b = pre.inputs({**obs, "prompt": b"pick up the cup"})
    c = pre.inputs({**obs, "prompt": np.array(b"pick up the cup")})
    assert np.array_equal(a.tokens, b.tokens) and np.array_equal(a.tokens, c.tokens)
