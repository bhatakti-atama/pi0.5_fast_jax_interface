"""Is a kernel's output right? Compared against a float32 reference, with bf16 tolerance.

bf16 keeps 8 bits of precision, so one rounding step is ~2⁻⁸ of a value
(primer §3.4). The tolerance allows a couple of such steps; a real bug (wrong
tile, wrong index map) is off by far more.
"""

from __future__ import annotations

import numpy as np


def _f32(a) -> np.ndarray:
    return np.asarray(a, dtype=np.float32)


def error_stats(out, ref) -> dict[str, float]:
    o, r = _f32(out), _f32(ref)
    err = np.abs(o - r)
    return {
        "max_abs": float(err.max()),
        "mean_abs": float(err.mean()),
        "ref_max_abs": float(np.abs(r).max()),
    }


def assert_close(out, ref, *, rtol: float = 2**-7, atol_frac: float = 2**-8) -> dict[str, float]:
    """Pass when |out − ref| ≤ rtol·|ref| + atol_frac·max|ref| everywhere. Returns error_stats.

    The atol term is relative to the largest reference value, so values near
    zero (where relative error is meaningless) aren't held to an impossible bar.
    """
    o, r = _f32(out), _f32(ref)
    if o.shape != r.shape:
        raise AssertionError(f"shape mismatch: out {o.shape} vs ref {r.shape}")
    stats = error_stats(o, r)
    allowed = rtol * np.abs(r) + atol_frac * stats["ref_max_abs"]
    excess = np.abs(o - r) - allowed
    if (excess > 0).any():
        worst = np.unravel_index(int(np.argmax(excess)), excess.shape)
        raise AssertionError(
            f"output differs from reference: max_abs={stats['max_abs']:.4g} "
            f"mean_abs={stats['mean_abs']:.4g} ref_max_abs={stats['ref_max_abs']:.4g}; "
            f"worst at {tuple(int(i) for i in worst)}: out={o[worst]:.6g} ref={r[worst]:.6g}"
        )
    return stats
