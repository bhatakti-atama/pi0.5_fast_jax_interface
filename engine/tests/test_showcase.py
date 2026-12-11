"""The repo as a showcase: committed parity fixtures, generated results, README consistency."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def git_ls_files(path: str) -> list[str]:
    """Basenames of the tracked files under `path` (relative to the repo root)."""
    out = subprocess.run(["git", "ls-files", path], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [Path(line).name for line in out.splitlines()]


@pytest.mark.parametrize("config", ["pi05_libero", "pi05_droid"])
@pytest.mark.parametrize("device", ["cpu", "tpu"])
def test_parity_fixtures_are_tracked(config, device):
    files = git_ls_files(f"results/fixtures/{config}/{device}")
    assert "meta.json" in files and sum(f.endswith(".npz") for f in files) == 32


def test_large_fixture_sets_stay_untracked():
    assert git_ls_files("results/fixtures/pi05_libero/activations") == []
