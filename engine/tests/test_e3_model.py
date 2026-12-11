"""E3: the engine runs each prompt at its length bucket. Tiny config (buckets 4, 8, 12), CPU.

Tolerance rel_l2 <= 1e-2, as for E2: the math is the same, only the matmul shapes change.
"""

import jax
import numpy as np
import pytest

from models.pi05 import model as model_mod
from models.pi05.buckets import pick_bucket
from models.pi05.options import VARIANTS
from parity_data import ModelInputs
from tests.helpers import rel_l2
from tests.test_engine import tiny_engine

TOL = 1e-2


def _inp(n_real: int, seed: int = 0) -> ModelInputs:
    """A full-length (12-token) request with n_real real tokens, as the tokenizer would produce it."""
    r = np.random.default_rng(seed)
    n = 12
    tokens = np.zeros(n, np.int32)
    tokens[:n_real] = r.integers(1, 300, n_real)
    return ModelInputs(
        images=r.uniform(-1, 1, (3, 28, 28, 3)).astype(np.float32),
        image_masks=np.array([True, True, False]),
        tokens=tokens,
        token_mask=np.arange(n) < n_real,
        state=r.standard_normal(32).astype(np.float32),
    )


def _noise():
    return np.random.default_rng(1).standard_normal((4, 32)).astype(np.float32)


def _count_traces(monkeypatch) -> list:
    traces = []
    real = model_mod.sample_actions

    def counting(*args, **kwargs):
        traces.append(args[2].tokens.shape[-1])  # Python side effects run only while tracing
        return real(*args, **kwargs)

    monkeypatch.setattr(model_mod, "sample_actions", counting)
    return traces


@pytest.mark.parametrize("n_real", [3, 4, 5, 8, 12])  # inside, boundary, next, boundary, last
def test_e3_matches_e2_across_buckets(n_real):
    assert tiny_engine().options == VARIANTS["e9"]  # the default is now E9
    e3 = tiny_engine().with_options(VARIANTS["e3"])
    e2 = e3.with_options(VARIANTS["e2"])
    inp = _inp(n_real)
    assert e3.bucket_for(inp) == pick_bucket(n_real, (4, 8, 12))
    a3 = e3.model_actions(inp, _noise(), num_steps=3)
    a2 = e2.model_actions(inp, _noise(), num_steps=3)
    assert rel_l2(a3, a2) <= TOL


def test_forced_bucket_matches_auto_bucket():
    eng = tiny_engine()
    inp = _inp(3)
    auto = np.asarray(eng.device_call(inp, _noise(), num_steps=3)())
    forced = np.asarray(eng.device_call(inp, _noise(), num_steps=3, bucket=12)())
    assert rel_l2(forced, auto) <= TOL
    with pytest.raises(ValueError):
        eng.device_call(_inp(10), _noise(), num_steps=3, bucket=8)  # would drop real tokens
    with pytest.raises(ValueError, match="bucket"):
        eng.device_call(inp, _noise(), num_steps=3, bucket=5)  # not a configured bucket


def test_no_trace_after_warmup_across_buckets(monkeypatch):
    traces = _count_traces(monkeypatch)
    eng = tiny_engine()
    ms = eng.warmup(num_steps=(3,))
    assert ms > 0
    assert sorted(traces) == [4, 8, 12]  # one program per bucket
    for n in (2, 6, 11, 2):
        eng.model_actions(_inp(n), _noise(), num_steps=3)
        eng.device_call(_inp(n), _noise(), num_steps=3)()
    assert sorted(traces) == [4, 8, 12]  # every request reused a warmed-up program


def test_e2_ignores_buckets(monkeypatch):
    traces = _count_traces(monkeypatch)
    e2 = tiny_engine().with_options(VARIANTS["e2"])
    inp = _inp(3)
    assert e2.bucket_for(inp) is None
    with pytest.raises(ValueError, match="bucket"):
        e2.device_call(inp, _noise(), num_steps=3, bucket=4)
    e2.warmup(num_steps=(3,))
    assert traces == [12]  # the single full-length shape
    e2.model_actions(inp, _noise(), num_steps=3)
    assert traces == [12]
