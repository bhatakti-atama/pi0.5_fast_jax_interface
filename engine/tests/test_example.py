import numpy as np

from examples import run_engine
from tests.test_engine import tiny_engine


def test_run_returns_actions_and_timings():
    eng = tiny_engine()
    actions, ms = run_engine.run(eng, {"seed": 0}, np.zeros((4, 32), np.float32), repeats=3)
    assert actions.shape == (4, 7) and len(ms) == 3 and all(t > 0 for t in ms)
