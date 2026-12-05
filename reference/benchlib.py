"""Timing, statistics and result files for every benchmark in this project.

The rules these helpers enforce come from the design spec §6 and primer §3.5:
exclude compile/warmup calls, block on the result *inside* the timer, report
percentiles, and save enough metadata that a number can be reproduced later.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import jax
import jaxlib
import numpy as np

# Project root = the folder above reference/. Used to find git commits no
# matter which directory a script is launched from.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def summarize_ms(samples_ms: Sequence[float]) -> dict[str, float]:
    """Percentiles of a list of per-call times in milliseconds.

    p50 is the typical call; p99 is the slow tail a robot actually feels
    (primer §2.3), so both are always reported.
    """
    if len(samples_ms) == 0:
        raise ValueError("summarize_ms needs at least one sample")
    a = np.asarray(samples_ms, dtype=np.float64)
    return {
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
        "mean": float(a.mean()),
        "n": int(a.size),
    }


def time_calls(
    fn: Callable[[], Any],
    *,
    warmup: int = 6,
    iters: int = 200,
    block: Callable[[Any], Any] = jax.block_until_ready,
) -> list[float]:
    """Run `fn` `warmup` times untimed, then `iters` times timed. Returns ms per call.

    JAX dispatches work asynchronously: `fn()` returns as soon as the work is
    *queued*, not when the GPU/TPU finishes (primer §3.1, point 4). So `block`
    must run inside the timed region, or we'd only measure how fast Python
    queues work. The default warmup of 6 = 1 compile call + 5 warmup calls.
    """
    for _ in range(warmup):
        block(fn())
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        block(fn())
        samples.append((time.perf_counter() - start) * 1000.0)
    return samples


def stage_split(t1_ms: float, t10_ms: float, num_steps: int = 10) -> dict[str, float]:
    """Split total latency into prefix (runs once) and per denoising step.

    With 1 step:  t1  = prefix + 1 * step
    With 10 steps: t10 = prefix + 10 * step
    Subtract: t10 - t1 = 9 * step. Then prefix = t1 - step.
    """
    per_step = (t10_ms - t1_ms) / (num_steps - 1)
    return {"per_step_ms": per_step, "prefix_ms": t1_ms - per_step}


def device_slug(device_kind: str) -> str:
    """'NVIDIA GeForce RTX 3080' -> 'nvidia-geforce-rtx-3080' (safe for file names)."""
    return re.sub(r"[^a-z0-9]+", "-", device_kind.lower()).strip("-")


def result_path(
    phase: str, device_kind: str, config: str, label: str, root: Path = Path("results")
) -> Path:
    return root / phase / f"{device_slug(device_kind)}-{config}-{label}.json"


def _git_commit(repo: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _commit_from_archive_file(path: Path) -> str:
    """Commit hash written into reference/COMMIT by `git archive` (see .gitattributes).

    Colab runs from a tarball made by reference/colab/pack.sh, which has no .git
    folder, so `git rev-parse` can't name the commit. git archive's `export-subst`
    replaces the file's `$Format:%H$` placeholder with the real hash instead.
    """
    try:
        text = path.read_text().strip()
    except OSError:
        return "unknown"
    is_hash = len(text) == 40 and all(c in "0123456789abcdef" for c in text)
    return text if is_hash else "unknown"


def collect_metadata(config: str, label: str) -> dict[str, str]:
    """Everything needed to tell later whether two numbers are comparable."""
    dev = jax.devices()[0]
    return {
        "device_kind": dev.device_kind,
        "platform": dev.platform,
        "jax_version": jax.__version__,
        "jaxlib_version": jaxlib.__version__,
        "openpi_commit": _git_commit(_PROJECT_ROOT / "third_party" / "openpi"),
        "project_commit": (
            _git_commit(_PROJECT_ROOT)
            if (_PROJECT_ROOT / ".git").exists()
            else _commit_from_archive_file(_PROJECT_ROOT / "reference" / "COMMIT")
        ),
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "libtpu_init_args": os.environ.get("LIBTPU_INIT_ARGS", ""),
        "date_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "config": config,
        "label": label,
    }


def write_result(path: Path, results: dict, metadata: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"metadata": metadata, "results": results}, indent=2))
    return path
