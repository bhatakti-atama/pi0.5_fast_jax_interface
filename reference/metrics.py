"""How far apart are two action chunks? The yardstick for every correctness check.

Two numbers per comparison, because they catch different failures:
- rel_l2: overall drift across the whole chunk (many small errors add up here).
- max_abs: the single worst value (one bad joint shows up here even if the rest is fine).
"""

from __future__ import annotations

import numpy as np


def compare_actions(a: np.ndarray, b: np.ndarray) -> dict:
    """Compare `a` against reference `b`. Shapes must match exactly."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    diff = np.abs(a - b)
    diff_norm = float(np.linalg.norm(a - b))
    ref_norm = float(np.linalg.norm(b))
    if ref_norm == 0.0:
        rel_l2 = 0.0 if diff_norm == 0.0 else float("inf")
    else:
        rel_l2 = diff_norm / ref_norm
    # Max over every axis except the last (the action dimension: one value per joint/gripper).
    per_dim = diff.reshape(-1, diff.shape[-1]).max(axis=0) if diff.size else np.zeros(0)
    return {
        "max_abs": float(diff.max()) if diff.size else 0.0,
        "rel_l2": rel_l2,
        "per_dim_max_abs": [float(x) for x in per_dim],
    }


def compare_sets(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict:
    """Compare two fixture sets by id. The order of the dicts doesn't matter; the ids must match."""
    if set(a) != set(b):
        raise ValueError(f"fixture ids differ: only in a={sorted(set(a) - set(b))}, only in b={sorted(set(b) - set(a))}")
    per_fixture = {k: compare_actions(a[k], b[k]) for k in sorted(a)}
    rels = [r["rel_l2"] for r in per_fixture.values()]
    return {
        "worst_max_abs": max(r["max_abs"] for r in per_fixture.values()),
        "worst_rel_l2": max(rels),
        "mean_rel_l2": float(np.mean(rels)),
        "per_fixture": per_fixture,
    }
