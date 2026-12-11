import jax
import numpy as np

from models.pi05 import model as model_mod
from models.pi05.config import get_config
from models.pi05.engine import Pi05Engine
from models.pi05.weights import random_params
from parity_data import ModelInputs


class StubPreprocessor:
    """Stands in for tokenizer + norm stats: the tiny config has neither."""

    def __init__(self, cfg):
        self.cfg = cfg

    def inputs(self, obs):
        r = np.random.default_rng(int(obs["seed"]))
        n = self.cfg.max_token_len
        return ModelInputs(
            images=r.uniform(-1, 1, (3, 28, 28, 3)).astype(np.float32),
            image_masks=np.array([True, True, False]),
            tokens=r.integers(0, self.cfg.vocab_size, n).astype(np.int32),
            token_mask=np.arange(n) < 5,
            state=np.zeros(32, np.float32),
        )

    def outputs(self, actions):
        return np.asarray(actions)[..., :7].astype(np.float64)


def tiny_engine():
    cfg = get_config("tiny")
    return Pi05Engine(cfg, random_params(cfg, jax.random.key(0)), StubPreprocessor(cfg))


def test_repeated_calls_identical():
    eng = tiny_engine()
    noise = np.random.default_rng(1).standard_normal((4, 32)).astype(np.float32)
    inp = eng.preprocessor.inputs({"seed": 0})
    call = eng.device_call(inp, noise, num_steps=3)
    outs = [np.asarray(call()) for _ in range(3)]
    assert all(np.array_equal(outs[0], o) for o in outs[1:])
    a, b = eng.model_actions(inp, noise, num_steps=3), eng.model_actions(inp, noise, num_steps=3)
    assert a.shape == (4, 32) and a.dtype == np.float32 and np.array_equal(a, b)
    assert np.array_equal(a, outs[0][0])
    assert eng.infer({"seed": 0}, noise).shape == (4, 7)


def test_compiles_once_per_num_steps(monkeypatch):
    traces = []
    real = model_mod.sample_actions

    def counting(*args, **kwargs):
        traces.append(kwargs["num_steps"])  # Python side effects run only while tracing
        return real(*args, **kwargs)

    monkeypatch.setattr(model_mod, "sample_actions", counting)
    eng = tiny_engine()
    noise = np.zeros((4, 32), np.float32)
    inp = eng.preprocessor.inputs({"seed": 0})
    for n in (1, 1, 3, 3):
        eng.model_actions(inp, noise, num_steps=n)
    assert traces == [1, 3]


def test_absent_slot_marked_present_raises():
    import dataclasses

    import pytest

    from models.pi05.options import VARIANTS

    eng = tiny_engine()  # default options: e9; tiny's present_slots = (0, 1)
    assert eng.options == VARIANTS["e9"]
    inp = dataclasses.replace(eng.preprocessor.inputs({"seed": 0}), image_masks=np.array([True, True, True]))
    noise = np.zeros((4, 32), np.float32)
    with pytest.raises(ValueError, match="right_wrist_0_rgb"):
        eng.model_actions(inp, noise)
    with pytest.raises(ValueError, match="right_wrist_0_rgb"):
        eng.device_call(inp, noise)
    eng.with_options(VARIANTS["e0"]).model_actions(inp, noise)  # E0 never skips, so it accepts the input


def test_with_options_shares_params_not_programs():
    from models.pi05.options import VARIANTS

    e2 = tiny_engine().with_options(VARIANTS["e2"])
    e0 = e2.with_options(VARIANTS["e0"])
    assert e0.params is e2.params and e0.preprocessor is e2.preprocessor and e0.cfg is e2.cfg
    assert e0.options == VARIANTS["e0"] and e2.options == VARIANTS["e2"]
    assert e0._fn(3) is not e2._fn(3)
    inp = e2.preprocessor.inputs({"seed": 0})
    noise = np.zeros((4, 32), np.float32)
    assert e0.model_actions(inp, noise, num_steps=3).shape == e2.model_actions(inp, noise, num_steps=3).shape


# ---- E9: one adaRMS table per step count ----


def _count_table_builds(monkeypatch) -> list:
    builds = []
    real = model_mod.make_adarms_table_fn

    def counting(cfg, num_steps):
        builds.append(num_steps)
        return real(cfg, num_steps)

    monkeypatch.setattr(model_mod, "make_adarms_table_fn", counting)
    return builds


def test_default_options_are_e9():
    from models.pi05.options import VARIANTS

    assert tiny_engine().options == VARIANTS["e9"]


def test_table_built_once_per_num_steps(monkeypatch):
    builds = _count_table_builds(monkeypatch)
    eng = tiny_engine()
    noise = np.zeros((4, 32), np.float32)
    inp = eng.preprocessor.inputs({"seed": 0})
    for n in (1, 1, 3, 3):
        eng.model_actions(inp, noise, num_steps=n)
    assert builds == [1, 3]


def test_e3_builds_no_table(monkeypatch):
    from models.pi05.options import VARIANTS

    builds = _count_table_builds(monkeypatch)
    eng = tiny_engine().with_options(VARIANTS["e3"])
    eng.model_actions(eng.preprocessor.inputs({"seed": 0}), np.zeros((4, 32), np.float32), num_steps=1)
    assert builds == []


def test_warmup_leaves_nothing_to_build(monkeypatch):
    import dataclasses

    eng = tiny_engine()
    eng.warmup(num_steps=(1, 3))
    builds = _count_table_builds(monkeypatch)
    traces = []
    real = model_mod.sample_actions

    def counting(*args, **kwargs):
        traces.append(kwargs["num_steps"])
        return real(*args, **kwargs)

    monkeypatch.setattr(model_mod, "sample_actions", counting)
    noise = np.zeros((4, 32), np.float32)
    base = eng.preprocessor.inputs({"seed": 0})
    for n_real in (3, 7, 11):  # one request in each tiny bucket (4, 8, 12)
        inp = dataclasses.replace(base, token_mask=np.arange(base.tokens.shape[0]) < n_real)
        for steps in (1, 3):
            eng.model_actions(inp, noise, num_steps=steps)
    assert traces == [] and builds == []


def test_switching_options_keeps_e3_unchanged():
    from models.pi05.options import VARIANTS

    e9 = tiny_engine()
    e3 = e9.with_options(VARIANTS["e3"])
    noise = np.random.default_rng(1).standard_normal((4, 32)).astype(np.float32)
    inp = e9.preprocessor.inputs({"seed": 0})
    before = e3.model_actions(inp, noise, num_steps=3)
    e9.model_actions(inp, noise, num_steps=3)
    after = e3.with_options(VARIANTS["e9"]).with_options(VARIANTS["e3"]).model_actions(inp, noise, num_steps=3)
    np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(before, e3.model_actions(inp, noise, num_steps=3))
    assert e9.with_options(VARIANTS["e3"]).params is e9.params
