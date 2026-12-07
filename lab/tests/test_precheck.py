"""Every block size the TPU sweeps will try compiles for a TPU (checked locally, no TPU)."""

from tools.precheck_tpu import precheck


def test_precheck_covers_both_labs_and_all_lower():
    results = precheck()
    kernels = {r["kernel"] for r in results}
    assert kernels == {"lab1-gelu", "lab2-matmul/prefix_mlp", "lab2-matmul/suffix_mlp"}
    failed = [r for r in results if r["status"] != "ok"]
    assert not failed, failed
    # Lab 1 blocks below one bf16 TPU tile are skipped by the sweep, so not checked here either.
    assert all(r["config"]["br"] >= 16 and r["config"]["bc"] >= 128 for r in results if r["kernel"] == "lab1-gelu")
