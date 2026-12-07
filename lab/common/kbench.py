"""Benchmarking for kernels, on top of Phase 1's benchlib (same rules, spec §6).

Phase 1's `time_calls` is the only timing loop in the project; this file adds
what kernels need on top: a separately timed first call, amortizing tiny ops
over `reps`, sweeps that survive configs that fail to compile, and result files
under results/phase2/.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax

# benchlib lives in <project>/reference/. Put it on the path from this file's
# location, so bench scripts also work when run with `python -m` (not only under pytest).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT / "reference") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "reference"))

import benchlib  # noqa: E402


def bench(fn: Callable[[], Any], *, iters: int = 100, reps: int = 1) -> dict:
    """Time `fn`. Returns per-op percentiles in ms (each call ÷ reps), plus first_call_ms.

    The first call includes compilation (primer §3.2), so it's reported on its
    own and never mixed into the steady-state numbers. `reps` is how many times
    one call of `fn` runs the op: a kernel that takes a few µs, timed alone,
    would mostly measure Python handing work to the device (primer §2.3,
    "fixed overheads"), so tiny ops are run `reps` times per timed call.
    """
    start = time.perf_counter()
    jax.block_until_ready(fn())
    first_call_ms = (time.perf_counter() - start) * 1e3
    samples = benchlib.time_calls(fn, warmup=5, iters=iters)
    out = benchlib.summarize_ms([s / reps for s in samples])
    out.update(first_call_ms=first_call_ms, reps=reps)
    return out


def _first_line(e: Exception) -> str:
    msg = str(e).strip().splitlines()
    return f"{type(e).__name__}: {msg[0] if msg else ''}"


def sweep(
    configs: list[dict],
    make_fn: Callable[[dict], Callable[[], Any]],
    *,
    iters: int = 100,
    reps: int = 1,
    check: Callable[[Any], Any] | None = None,
) -> list[dict]:
    """Benchmark each config. A config that fails (bad block, too much on-chip memory,
    a compile error on the first call) is recorded as a failure, not as a slow time,
    and the sweep goes on.

    `check(output)` (optional) runs on one output before timing and must raise
    AssertionError if the output is wrong; such a config is recorded as "wrong"
    and not timed. A fast wrong kernel is not a result, and on our RTX 3080
    (faulty VRAM, lab1_elementwise/NOTES.md) outputs can be silently corrupted.
    """
    results = []
    for config in configs:
        try:
            fn = make_fn(config)
            if check is not None:
                try:
                    check(jax.block_until_ready(fn()))
                except AssertionError as e:
                    results.append({"config": config, "status": "wrong", "error": _first_line(e)})
                    continue
            timing = bench(fn, iters=iters, reps=reps)
        except Exception as e:  # noqa: BLE001 - any failure is a result worth recording
            results.append({"config": config, "status": "failed", "error": _first_line(e)})
        else:
            results.append({"config": config, "status": "ok", "timing": timing})
    return results


def save(kernel: str, label: str, results: dict, extra_meta: dict) -> Path:
    """Write results/phase2/<device>-<kernel>-<label>.json with full metadata."""
    meta = benchlib.collect_metadata(kernel, label)
    meta.update(extra_meta)
    path = benchlib.result_path("phase2", meta["device_kind"], kernel, label, root=_PROJECT_ROOT / "results")
    return benchlib.write_result(path, results, meta)
