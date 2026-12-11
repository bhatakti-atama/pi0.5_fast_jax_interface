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


# ---- generated results table and chart ----

from tools import showcase  # noqa: E402


def test_load_rows_reads_committed_results():
    rows = showcase.load_rows(RESULTS)
    assert len(rows) == 5 and rows[0].label.startswith("openpi")
    assert rows[0].libero_p50 == pytest.approx(52.70, abs=0.01)
    assert rows[-1].libero_p50 == pytest.approx(26.79, abs=0.01)
    assert rows[-1].droid_p50 == pytest.approx(27.39, abs=0.01)


def test_table_has_every_step_and_speedup():
    md = showcase.results_table_md(showcase.load_rows(RESULTS))
    assert "26.79 / 27.05" in md and "1.97×" in md and md.count("\n|") >= 6


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_render_chart_writes_svg(tmp_path, mode):
    pytest.importorskip("matplotlib")
    showcase.render_chart(showcase.load_rows(RESULTS), tmp_path / "c.svg", mode=mode)
    text = (tmp_path / "c.svg").read_text()
    assert text.startswith("<?xml") and "E9" in text and "26.8" in text
