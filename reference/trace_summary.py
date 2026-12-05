"""Summarize a jax.profiler trace: where does device time go during each inference?

Run:
  uv run --project third_party/openpi python reference/trace_summary.py <path/to/perfetto_trace.json.gz>

Reads the Chrome/Perfetto JSON trace written by trace_openpi.py. For each
`infer_i` span on the host it measures:
- busy: time the device was running at least one kernel,
- idle: wall time minus busy (gaps where the device waited on the host),
- kernel count,
and lists the kernel families that take the most total time.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path


def load_trace_events(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    return data["traceEvents"] if isinstance(data, dict) else data


def kernel_family(name: str) -> str:
    """Group numbered variants: 'loop_add_fusion_3' and 'loop_add_fusion.4' -> 'loop_add_fusion'."""
    return re.sub(r"([._]\d+)+$", "", name)


def _union_length(intervals: list[tuple[float, float]]) -> float:
    """Total length covered by possibly overlapping intervals (overlaps counted once)."""
    total, end = 0.0, float("-inf")
    for s, e in sorted(intervals):
        if s > end:
            total += e - s
            end = e
        elif e > end:
            total += e - end
            end = e
    return total


def summarize(events: list[dict], span_prefix: str = "infer_", top_n: int = 10) -> dict:
    procs = {e["pid"]: e["args"]["name"] for e in events if e.get("ph") == "M" and e.get("name") == "process_name"}
    device_pids = {pid for pid, name in procs.items() if name.startswith("/device:")}
    spans = sorted(
        (e["ts"], e["ts"] + e["dur"])
        for e in events
        if e.get("ph") == "X" and e["pid"] not in device_pids and e.get("name", "").startswith(span_prefix)
    )
    if not spans:
        raise ValueError(f"no host spans named {span_prefix}* in trace")
    kernels = [e for e in events if e.get("ph") == "X" and e["pid"] in device_pids]

    busy = idle = count = 0.0
    family_time: dict[str, float] = defaultdict(float)
    family_count: dict[str, int] = defaultdict(int)
    for start, end in spans:
        inside = [k for k in kernels if start <= k["ts"] < end]
        b = _union_length([(k["ts"], min(k["ts"] + k["dur"], end)) for k in inside])
        busy += b
        idle += (end - start) - b
        count += len(inside)
        for k in inside:
            fam = kernel_family(k["name"])
            family_time[fam] += k["dur"]
            family_count[fam] += 1

    n = len(spans)
    total_kernel_time = sum(family_time.values()) or 1.0
    top = sorted(family_time, key=family_time.get, reverse=True)[:top_n]
    us_to_ms = 1 / 1000  # trace timestamps are in microseconds
    return {
        "n_calls": n,
        "wall_ms_per_call": sum(e - s for s, e in spans) / n * us_to_ms,
        "busy_ms_per_call": busy / n * us_to_ms,
        "idle_ms_per_call": idle / n * us_to_ms,
        "kernels_per_call": count / n,
        "top_kernels": [
            {
                "family": f,
                "ms_per_call": family_time[f] / n * us_to_ms,
                "count_per_call": family_count[f] / n,
                "pct_of_kernel_time": 100.0 * family_time[f] / total_kernel_time,
            }
            for f in top
        ],
    }


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args(argv)
    s = summarize(load_trace_events(args.trace), top_n=args.top)
    print(f"calls: {s['n_calls']}  wall {s['wall_ms_per_call']:.1f} ms  busy {s['busy_ms_per_call']:.1f} ms  "
          f"idle {s['idle_ms_per_call']:.1f} ms  kernels/call {s['kernels_per_call']:.0f}")
    for t in s["top_kernels"]:
        print(f"  {t['ms_per_call']:7.2f} ms  {t['pct_of_kernel_time']:5.1f}%  x{t['count_per_call']:6.0f}  {t['family']}")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(s, indent=2))
    return s


if __name__ == "__main__":
    main()
