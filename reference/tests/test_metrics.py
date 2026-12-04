import numpy as np
import pytest

from metrics import compare_actions, compare_sets


def test_identical_is_zero():
    x = np.ones((10, 32), np.float32)
    r = compare_actions(x, x)
    assert r["max_abs"] == 0.0 and r["rel_l2"] == 0.0 and len(r["per_dim_max_abs"]) == 32

def test_known_difference():
    b = np.zeros((2, 3)); b[0, 0] = 2.0
    a = b.copy(); a[1, 2] = 1.0
    r = compare_actions(a, b)
    assert r["max_abs"] == 1.0 and r["rel_l2"] == pytest.approx(0.5)
    assert r["per_dim_max_abs"] == [0.0, 0.0, 1.0]

def test_shape_mismatch_raises():
    with pytest.raises(ValueError): compare_actions(np.zeros((10, 32)), np.zeros((15, 32)))

def test_compare_sets_by_id_not_order():
    a = {"f0": np.zeros((2, 2)), "f1": np.ones((2, 2))}
    b = {"f1": np.ones((2, 2)), "f0": np.zeros((2, 2))}
    assert compare_sets(a, b)["worst_max_abs"] == 0.0

def test_compare_sets_id_mismatch_raises():
    with pytest.raises(ValueError): compare_sets({"f0": np.zeros(1)}, {"f1": np.zeros(1)})
