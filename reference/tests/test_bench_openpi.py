import json
from pathlib import Path

import pytest

import bench_openpi

pytestmark = pytest.mark.slow

_FIXTURES = Path(__file__).resolve().parents[2] / "results/fixtures/pi05_libero/gpu"


def test_bench_writes_expected_result(tmp_path):
    path = bench_openpi.main(
        ["--config", "pi05_libero", "--fixtures", str(_FIXTURES), "--iters", "20"], results_root=tmp_path
    )
    data = json.loads(Path(path).read_text())
    r = data["results"]
    for keys in [
        ("device", "num_steps_10", "p50"),
        ("device", "num_steps_1", "p50"),
        ("device", "stage_split", "prefix_ms"),
        ("end_to_end", "p99"),
        ("openpi_reported_infer_ms", "p50"),
    ]:
        node = r
        for k in keys:
            node = node[k]
    assert r["device"]["num_steps_10"]["p50"] > r["device"]["num_steps_1"]["p50"] > 0
    assert data["metadata"]["config"] == "pi05_libero"
