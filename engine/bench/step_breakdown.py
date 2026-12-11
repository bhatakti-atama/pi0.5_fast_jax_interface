"""Where does one denoising step's time go? A per-source-line table of a TPU trace.

Run from engine/ (CPU is fine: this only reads a trace that a TPU run already recorded):
  uv run python -m bench.step_breakdown --trace <...10step/plugins/profile/*/*.trace.json.gz> \
      --summary ../results/phase3/tpu-v5-lite-pi05_libero-e3-trace-summary.json --prefix-len 544

Why this exists: the E3 trace said each denoising step takes 1.37 ms, and the write-up guessed
the step reads its ~0.62 GB of weights slowly. Time alone can't tell "slow reads" from "more
reads than we thought". A step is memory-bound (primer §2.2): its time is bytes moved ÷ the
rate they move at. So this tool gets both numbers for every kernel in the step.

How the step shows up in the compiled program: `jax.lax.while_loop` over the denoising steps
becomes an XLA `while` op, and inside it the `lax.scan` over the action expert's 18 layers is
another `while`. In a trace of the 10-step program, the scan's `while` runs exactly 10 times
per inference: one run = one denoising step. That's how `step_windows` finds it, without
hard-coding an op name that changes between compiles.

What the TPU trace gives for each op (in its `args`): `bytes_accessed` (XLA's cost-model count
of HBM bytes read + written, not a hardware counter), `model_flops`, `hlo_category` and `source`
(the Python file:line that produced it).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
from collections import defaultdict
from pathlib import Path

import models.pi05  # noqa: F401  (puts reference/ on sys.path)
from benchlib import _PROJECT_ROOT, _git_commit, result_path, write_result
from models.pi05.config import get_config
from trace_summary import _exclusive_durations, load_trace_events

# A control-flow op's bytes_accessed counts its whole body, whose ops are counted one by one
# already. Adding it too would count the same bytes twice.
CONTROL_FLOW = frozenset({"while", "conditional", "call"})

_EXAMPLE_CHARS = 300


def device_rows(events: list[dict]) -> tuple[list[dict], list[dict]]:
    """(program runs, ops) from the device's "XLA Modules" and "XLA Ops" timeline rows, by start time."""
    procs = {e["pid"]: e["args"]["name"] for e in events if e.get("ph") == "M" and e.get("name") == "process_name"}
    device_pids = {pid for pid, name in procs.items() if name.startswith("/device:")}
    threads = {
        (e["pid"], e.get("tid")): e["args"]["name"]
        for e in events
        if e.get("ph") == "M" and e.get("name") == "thread_name" and e["pid"] in device_pids
    }
    rows = defaultdict(list)
    for e in events:
        if e.get("ph") == "X":
            rows[threads.get((e["pid"], e.get("tid")))].append(e)
    if not rows["XLA Modules"]:
        raise ValueError("step_breakdown needs a TPU trace: no 'XLA Modules' row (GPU/CPU traces have none)")
    by_ts = lambda e: e["ts"]  # noqa: E731
    return sorted(rows["XLA Modules"], key=by_ts), sorted(rows["XLA Ops"], key=by_ts)


def _category(op: dict) -> str:
    return op.get("args", {}).get("hlo_category", "?")


def step_windows(modules: list[dict], ops: list[dict], num_steps: int) -> list[tuple[float, float, int]]:
    """(start µs, end µs, id of the while event) for every denoising step in the trace.

    The step is the one `while` op (by exact name, e.g. `while.57`: every run of the same op
    keeps its name) that runs exactly `num_steps` times in every program run.
    """
    whiles = [o for o in ops if _category(o) == "while"]
    per_run = []  # one {while op name: count} per program run
    for m in modules:
        counts: dict[str, int] = defaultdict(int)
        for o in whiles:
            if m["ts"] <= o["ts"] < m["ts"] + m["dur"]:
                counts[o["name"]] += 1
        per_run.append(counts)
    families = set().union(*per_run)
    steps = [f for f in families if all(run.get(f) == num_steps for run in per_run)]
    if len(steps) != 1:
        seen = ", ".join(f"{f}: {[run.get(f, 0) for run in per_run]}" for f in sorted(families))
        raise ValueError(
            f"expected exactly one while op running {num_steps} times per program run, found "
            f"{len(steps)}. Counts per run: {seen or 'no while ops'}"
        )
    return [(o["ts"], o["ts"] + o["dur"], id(o)) for o in whiles if o["name"] == steps[0]
            and any(m["ts"] <= o["ts"] < m["ts"] + m["dur"] for m in modules)]


def step_table(ops: list[dict], windows: list[tuple[float, float, int]]) -> dict:
    """Group the ops inside the step windows by (source line, category); totals per step."""
    # Each op's own time (nested ops subtracted), with the same rule as trace_summary.summarize.
    own: dict[int, float] = {}
    by_row = defaultdict(list)
    for o in ops:
        by_row[(o["pid"], o.get("tid"))].append(o)
    for row_ops in by_row.values():
        own.update(zip(map(id, row_ops), _exclusive_durations(row_ops)))

    groups: dict[tuple[str, str], dict] = {}
    n = len(windows)
    total_us = total_bytes = 0.0
    n_ops = no_bytes = 0
    for start, end, own_id in windows:
        for o in ops:
            if not (start <= o["ts"] < end) or id(o) == own_id:
                continue
            args = o.get("args", {})
            cat = _category(o)
            src = args.get("source", "?").rsplit("/", 1)[-1]
            g = groups.setdefault((src, cat), {"us": 0.0, "bytes": 0, "flops": 0, "count": 0,
                                               "example": args.get("long_name", o["name"])[:_EXAMPLE_CHARS]})
            b = 0 if cat in CONTROL_FLOW else int(args.get("bytes_accessed", 0))
            if "bytes_accessed" not in args and cat not in CONTROL_FLOW:
                no_bytes += 1
            g["us"] += own[id(o)]
            g["bytes"] += b
            g["flops"] += int(args.get("model_flops", 0))
            g["count"] += 1
            total_us += own[id(o)]
            total_bytes += b
            n_ops += 1

    def rate(nbytes: float, us: float) -> float | None:
        return nbytes / us / 1e3 if us > 0 else None  # bytes per µs ÷ 1e3 = GB/s

    rows = [
        {
            "source": src,
            "category": cat,
            "count_per_step": g["count"] / n,
            "ms_per_step": g["us"] / n / 1e3,
            "mb_per_step": g["bytes"] / n / 1e6,
            "gflop_per_step": g["flops"] / n / 1e9,
            "gb_per_s": rate(g["bytes"], g["us"]),
            "pct_of_step_time": 100.0 * g["us"] / total_us if total_us else 0.0,
            "example": g["example"],
        }
        for (src, cat), g in groups.items()
    ]
    rows.sort(key=lambda r: r["ms_per_step"], reverse=True)
    return {
        "n_steps": n,
        "ops_per_step": n_ops / n,
        "ms_per_step": total_us / n / 1e3,
        "mb_per_step": total_bytes / n / 1e6,
        "gb_per_s": rate(total_bytes, total_us),
        "ops_without_bytes": no_bytes / n,
        "rows": rows,
    }


_BF16 = 2  # bytes per value; the trace shows the expert's stacked weights and the KV cache are bf16


def byte_budget(cfg, prefix_len: int) -> dict[str, int]:
    """Bytes one denoising step must read from HBM: the action expert's weights plus the KV cache.

    Each step runs all 18 expert layers once, and its weights don't fit on-chip (VMEM is 128 MiB),
    so every step reads all of them again. Groups (with the gemma.py code that reads them):
    - attention: q, kv and o projections (`_qkv`, `_attend`);
    - mlp: the gate/up pair and the down projection (`_mlp`);
    - adarms: 2 adaRMS norms per layer plus the final one (`ada_rms_norm`). Each has a
      [width, 3·width] kernel and a [3·width] bias: the time embedding becomes 3 vectors
      (scale, shift, gate). The old "0.62 GB per step" figure left these out;
    - kv_cache: every layer's cached prefix keys and values, which the action tokens attend to.
    Left out: action in/out projections and the time MLP (< 5 MB together).
    """
    e = cfg.expert
    w, layers = e.width, e.depth
    q = layers * e.num_heads * w * e.head_dim
    kv = layers * 2 * e.num_kv_heads * w * e.head_dim
    o = layers * e.num_heads * e.head_dim * w
    gating = layers * 2 * w * e.mlp_dim
    linear = layers * e.mlp_dim * w
    one_norm = w * 3 * w + 3 * w  # kernel + bias
    adarms = (layers * 2 + 1) * one_norm
    cache = layers * prefix_len * e.num_kv_heads * e.head_dim * 2  # k and v
    budget = {"attention": q + kv + o, "mlp": gating + linear, "adarms": adarms, "kv_cache": cache}
    budget = {k: v * _BF16 for k, v in budget.items()}
    budget["total"] = sum(budget.values())
    return budget


PEAK_GB_S = 819.0  # v5e HBM peak (primer §2.4)
PRACTICAL_GB_S = 700.0  # what Phase 2's streaming kernels reached on the same chip


def _relative(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(_PROJECT_ROOT))
    except ValueError:
        return str(path)


def run(trace: Path, summary_json: Path, *, config: str, prefix_len: int, num_steps: int = 10,
        label: str = "e3-step-breakdown", results_root: Path, top: int = 25) -> Path:
    """Table one trace's denoising step, compare it with the byte budget, write one result file.

    `summary_json` is the trace_engine result recorded with the trace. Its metadata (device,
    JAX version, commit and flags of the run that made the trace) becomes this file's metadata,
    because that's the run these numbers describe. Its 10-step and 1-step wall times give an
    independent per-step time to check the table against (benchmark rule 6's split).
    """
    summary = json.loads(Path(summary_json).read_text())
    meta = summary["metadata"]
    if meta.get("config") != config:
        raise ValueError(f"the summary is for {meta.get('config')!r}, not {config!r}")

    modules, ops = device_rows(load_trace_events(Path(trace)))
    table = step_table(ops, step_windows(modules, ops, num_steps))
    budget = byte_budget(get_config(config), prefix_len)
    s10 = summary["results"]["num_steps_10"]["wall_ms_per_call"]
    s1 = summary["results"]["num_steps_1"]["wall_ms_per_call"]
    results = {
        "step": {**table, "rows": table["rows"][:top]},
        "budget": budget,
        "budget_ratio": table["mb_per_step"] * 1e6 / budget["total"],
        "ideal_ms_per_step": budget["total"] / (PEAK_GB_S * 1e9) * 1e3,
        "practical_ms_per_step": budget["total"] / (PRACTICAL_GB_S * 1e9) * 1e3,
        "cross_check": {"trace_ms_per_step_from_split": (s10 - s1) / 9, "prefix_len": prefix_len},
    }
    metadata = {
        **meta,
        "label": label,
        "source_trace": _relative(trace),
        "analysis_commit": _git_commit(_PROJECT_ROOT),
        "analysis_date_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }
    path = write_result(result_path("phase3", meta["device_kind"], config, label, root=results_root), results, metadata)

    t = table
    print(f"step: {t['ms_per_step']:.3f} ms (trace split {results['cross_check']['trace_ms_per_step_from_split']:.3f})  "
          f"{t['mb_per_step']:.1f} MB  {t['gb_per_s']:.0f} GB/s  ops {t['ops_per_step']:.0f}  x{t['n_steps']} steps")
    print(f"budget: {budget['total'] / 1e6:.1f} MB (measured/budget {results['budget_ratio']:.3f})  "
          f"ideal {results['ideal_ms_per_step']:.3f} ms at {PEAK_GB_S:.0f} GB/s, "
          f"{results['practical_ms_per_step']:.3f} ms at {PRACTICAL_GB_S:.0f} GB/s")
    for r in t["rows"][:top]:
        gbs = f"{r['gb_per_s']:6.0f}" if r["gb_per_s"] is not None else "     -"
        print(f"  {r['ms_per_step']:.4f} ms  {r['mb_per_step']:8.2f} MB  {gbs} GB/s  x{r['count_per_step']:4.0f}  "
              f"{r['source']}  ({r['category']})")
    print(f"wrote {path}")
    return path


def main(argv: list[str] | None = None, results_root: Path = Path("../results")) -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--trace", required=True, type=Path, help="the 10-step *.trace.json.gz")
    p.add_argument("--summary", required=True, type=Path, help="trace_engine's result JSON for the same run")
    p.add_argument("--config", default="pi05_libero")
    p.add_argument("--prefix-len", required=True, type=int, help="prefix tokens: image tokens + prompt bucket")
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--label", default="e3-step-breakdown")
    a = p.parse_args(argv)
    return run(a.trace, a.summary, config=a.config, prefix_len=a.prefix_len, num_steps=a.num_steps,
               label=a.label, results_root=results_root)


if __name__ == "__main__":
    main()
