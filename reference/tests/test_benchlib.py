import json
import time
from pathlib import Path

import pytest

from benchlib import (
    collect_metadata,
    device_slug,
    result_path,
    stage_split,
    summarize_ms,
    time_calls,
    write_result,
)


def test_summarize_ms_percentiles():
    s = summarize_ms(list(range(1, 101)))  # 1..100
    assert s["n"] == 100 and s["max"] == 100 and s["mean"] == 50.5
    assert s["p50"] == pytest.approx(50.5) and s["p99"] == pytest.approx(99.01)


def test_summarize_ms_empty_raises():
    with pytest.raises(ValueError):
        summarize_ms([])


def test_time_calls_excludes_warmup_and_blocks_each_call():
    calls, blocked = [], []
    out = time_calls(
        lambda: calls.append(1) or len(calls), warmup=3, iters=5, block=lambda r: blocked.append(r)
    )
    assert len(calls) == 8 and len(out) == 5
    # Every call is blocked, warmup included: unfinished warmup work would
    # otherwise spill into the first timed sample.
    assert blocked == [1, 2, 3, 4, 5, 6, 7, 8]


def test_time_calls_measures_blocking_time():
    out = time_calls(lambda: None, warmup=0, iters=3, block=lambda r: time.sleep(0.01))
    assert min(out) >= 10.0


def test_stage_split():
    assert stage_split(30.0, 48.0) == {"per_step_ms": 2.0, "prefix_ms": 28.0}


def test_device_slug():
    assert device_slug("NVIDIA GeForce RTX 3080") == "nvidia-geforce-rtx-3080"
    assert device_slug("TPU v5 lite") == "tpu-v5-lite"


def test_result_path():
    assert result_path("phase1", "TPU v5 lite", "pi05_libero", "device") == Path(
        "results/phase1/tpu-v5-lite-pi05_libero-device.json"
    )


def test_write_result_roundtrip(tmp_path):
    p = write_result(tmp_path / "a/b.json", {"p50": 1.0}, {"config": "x"})
    assert json.loads(p.read_text()) == {"metadata": {"config": "x"}, "results": {"p50": 1.0}}


def test_collect_metadata_keys():
    m = collect_metadata("pi05_libero", "device")
    assert set(m) >= {
        "device_kind", "platform", "jax_version", "jaxlib_version", "openpi_commit",
        "project_commit", "xla_flags", "date_utc", "config", "label",
    }


def test_commit_from_archive_file(tmp_path):
    from benchlib import _commit_from_archive_file

    f = tmp_path / "COMMIT"
    assert _commit_from_archive_file(f) == "unknown"  # missing
    f.write_text("$Format:%H$\n")  # placeholder: a checkout, not an archive
    assert _commit_from_archive_file(f) == "unknown"
    f.write_text("35bb36df7ef3cb83370fbad09c762d55e8b7f948\n")  # filled in by git archive
    assert _commit_from_archive_file(f) == "35bb36df7ef3cb83370fbad09c762d55e8b7f948"
