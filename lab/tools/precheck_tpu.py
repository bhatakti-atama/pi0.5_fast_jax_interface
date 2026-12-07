"""Compile every block size the TPU sweeps will try, for a TPU, on this machine (CPU only).

Run from lab/ before a Colab session:   uv run python -m tools.precheck_tpu

Uses JAX's cross-platform lowering (common/tpu_lower.py): no TPU and no GPU
needed. A config that fails here would fail on Colab too, so fix it (or drop it
from the sweep) before spending TPU time. VMEM out-of-memory isn't caught here;
it only shows in the final compile on a real TPU.
"""

from __future__ import annotations

import functools
import itertools
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # never touch the (faulty) GPU for this

from common.tpu_lower import lower_for_tpu, spec  # noqa: E402
from lab1_elementwise.bench import COLS_SWEEP, ROWS_SWEEP, tpu_block_supported  # noqa: E402
from lab1_elementwise.kernel import LAB1_SHAPE, gelu_affine  # noqa: E402
from lab2_matmul.bench import SWEEPS  # noqa: E402
from lab2_matmul.matmul_tpu import matmul_tpu  # noqa: E402
from lab2_matmul.shapes import LAB2_SHAPES  # noqa: E402


def _try(kernel: str, config: dict, fn, *specs) -> dict:
    try:
        lower_for_tpu(fn, *specs)
    except Exception as e:  # noqa: BLE001 - any lowering error is the result
        msg = str(e).strip().splitlines()
        return {"kernel": kernel, "config": config, "status": "failed",
                "error": f"{type(e).__name__}: {msg[0] if msg else ''}"}
    return {"kernel": kernel, "config": config, "status": "ok"}


def precheck() -> list[dict]:
    """Lower every TPU sweep config of Labs 1 and 2. Lab 2 checks the full grid of
    axis values (a superset of the one-axis-at-a-time sweep, which picks values at run time)."""
    results = []
    rows, cols = LAB1_SHAPE
    for br, bc in itertools.product(ROWS_SWEEP, COLS_SWEEP):
        if not tpu_block_supported(br, bc):
            continue  # the sweep skips these on TPU too
        results.append(_try("lab1-gelu", {"br": br, "bc": bc}, functools.partial(gelu_affine, block=(br, bc)),
                            spec((rows, cols)), spec((1, cols)), spec((1, cols))))
    for name, axes in SWEEPS["tpu"].items():
        m, k, n = LAB2_SHAPES[name]
        for values in itertools.product(*axes.values()):
            cfg = dict(zip(axes.keys(), values))
            if cfg["bk"] > k:
                continue  # the matmul can't take a K block larger than K
            results.append(_try(f"lab2-matmul/{name}", cfg, functools.partial(matmul_tpu, **cfg),
                                spec((m, k)), spec((k, n))))
    return results


def main():
    results = precheck()
    for r in results:
        if r["status"] != "ok":
            print(f"FAILED {r['kernel']} {r['config']}: {r['error']}")
    n_ok = sum(r["status"] == "ok" for r in results)
    print(f"{n_ok}/{len(results)} TPU sweep configs lower for TPU "
          f"(VMEM limits are only checked by the real compile on Colab)")
    raise SystemExit(0 if n_ok == len(results) else 1)


if __name__ == "__main__":
    main()
