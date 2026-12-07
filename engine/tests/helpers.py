"""Paths and small helpers shared by the engine tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_ROOT = PROJECT_ROOT / "results" / "fixtures"
CHECKPOINT_ROOT = Path.home() / ".cache" / "openpi" / "openpi-assets" / "checkpoints"


def need(path: Path) -> Path:
    """Skip the calling test (with the reason) when Task 1's parity data isn't on disk yet."""
    if not path.exists():
        pytest.skip(f"missing {path} (made by reference/make_parity_data.py)")
    return path


def rel_l2(out, ref) -> float:
    out = np.asarray(out, np.float64)
    ref = np.asarray(ref, np.float64)
    return float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
