"""Record and summarize a profiler trace of steady-state engine inferences.

Run from engine/ (on Colab: through engine/colab/trace_engine_tpu.sh):
  uv run python -m bench.trace_engine --config pi05_libero --fixtures ../results/fixtures/pi05_libero/tpu

Why this exists: E1's biggest planned item, removing the per-layer weight slicing (B8), was
sized from openpi's Phase 1 trace on JAX 0.5.3. There, `dynamic-slice` fusions took 11.6 ms
(22%) of each 52 ms inference. E0 runs the same stacked-weights + `lax.scan` structure but is
compiled by JAX 0.12.1 and is 9.5 ms faster. This script checks whether the newer compiler
already removed that slicing, before anyone builds E1 around it.

It traces two programs, the same pair the benchmark times:
- num_steps=10: the whole inference;
- num_steps=1: prefix + one step. The 10-step minus 1-step difference is 9 denoising steps,
  so per-kernel time can be split between the prefix and the steps.

Output: one result file (`<device>-<config>-<label>.json`, metadata included) holding both
summaries plus a `dynamic_slice` block. The raw traces go under results/phase3/traces/ (not
committed; open the *.trace.json.gz file in https://ui.perfetto.dev).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax

import models.pi05  # noqa: F401  (puts reference/ on sys.path)
from benchlib import collect_metadata, device_slug, result_path, write_result
from fixtures import load_fixtures
from models.pi05.engine import Pi05Engine
from models.pi05.options import VARIANTS, get_options, name_of
from trace_summary import load_trace_events, summarize

_WARMUP = 6  # same as reference/trace_openpi.py: the compile call plus 5, so compiling isn't traced
_TRACED_CALLS = 5
_STEPS = (10, 1)


def _is_slice(family: str) -> bool:
    # XLA names fusions after the ops inside them, e.g. "dynamic-slice_bitcast_fusion".
    return "dynamic-slice" in family or "dynamic_slice" in family


def slice_totals(summary: dict) -> dict:
    """Total time in kernel families whose name says they slice (B8's cost)."""
    rows = [k for k in summary["top_kernels"] if _is_slice(k["family"])]
    return {
        "ms_per_call": sum(k["ms_per_call"] for k in rows),
        "pct_of_kernel_time": sum(k["pct_of_kernel_time"] for k in rows),
        "families": [k["family"] for k in rows],
    }


def find_trace_file(out_dir: Path) -> Path:
    files = sorted(out_dir.glob("plugins/profile/*/*.trace.json.gz"))
    if not files:
        raise FileNotFoundError(f"no *.trace.json.gz under {out_dir}/plugins/profile/")
    return files[-1]  # newest run if the folder was reused


def record(engine: Pi05Engine, inp, noise, num_steps: int, out_dir: Path) -> Path:
    call = engine.device_call(inp, noise, num_steps=num_steps)
    for _ in range(_WARMUP):
        jax.block_until_ready(call())
    out_dir.mkdir(parents=True, exist_ok=True)
    with jax.profiler.trace(str(out_dir), create_perfetto_trace=True):
        for i in range(_TRACED_CALLS):
            # On TPU the summary uses the device's own program runs; these host spans are for
            # the GPU/CPU path and for finding calls by eye in Perfetto.
            with jax.profiler.TraceAnnotation(f"infer_{i}"):
                jax.block_until_ready(call())
    return find_trace_file(out_dir)


def run(engine: Pi05Engine, fixtures, *, label: str, results_root: Path, top: int = 15) -> Path:
    device_kind = jax.devices()[0].device_kind
    inp = engine.preprocessor.inputs(fixtures[0].obs)
    trace_root = results_root / "phase3" / "traces"

    summaries, slices = {}, {}
    for n in _STEPS:
        trace = record(engine, inp, fixtures[0].noise, n, trace_root / f"{device_slug(device_kind)}-{engine.cfg.name}-{label}-{n}step")
        # Summarize every family (top_n large) so the slice totals don't miss a small one,
        # then keep only the top `top` in the file to keep it readable.
        full = summarize(load_trace_events(trace), top_n=10_000)
        slices[n] = slice_totals(full)
        summaries[f"num_steps_{n}"] = {**full, "top_kernels": full["top_kernels"][:top], "trace_file": str(trace)}

    per_step = (slices[10]["ms_per_call"] - slices[1]["ms_per_call"]) / 9
    results = {
        **summaries,
        "dynamic_slice": {
            "num_steps_10": slices[10],
            "num_steps_1": slices[1],
            # Same split as benchlib.stage_split, applied to the slice time only.
            "per_step_ms": per_step,
            "prefix_ms": slices[1]["ms_per_call"] - per_step,
        },
        "fixture": fixtures[0].id,
    }
    path = write_result(
        result_path("phase3", device_kind, engine.cfg.name, label, root=results_root),
        results,
        {**collect_metadata(engine.cfg.name, label), "variant": name_of(engine.options)},
    )

    s10, ds = summaries["num_steps_10"], results["dynamic_slice"]
    print(f"10 steps: wall {s10['wall_ms_per_call']:.2f} ms  busy {s10['busy_ms_per_call']:.2f} ms  "
          f"idle {s10['idle_ms_per_call']:.3f} ms  kernels/call {s10['kernels_per_call']:.0f}")
    for k in s10["top_kernels"]:
        print(f"  {k['ms_per_call']:7.2f} ms  {k['pct_of_kernel_time']:5.1f}%  x{k['count_per_call']:6.0f}  {k['family']}")
    print(f"dynamic-slice: {ds['num_steps_10']['ms_per_call']:.2f} ms/inference "
          f"({ds['num_steps_10']['pct_of_kernel_time']:.1f}%); prefix ~{ds['prefix_ms']:.2f} ms, "
          f"per step ~{ds['per_step_ms']:.3f} ms  (openpi on JAX 0.5.3: 11.63 ms, 22.5%)")
    print(f"wrote {path}")
    return path


def main(argv: list[str] | None = None, results_root: Path = Path("../results")) -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="pi05_libero")
    p.add_argument("--fixtures", required=True, type=Path)
    p.add_argument("--label", default="e9-trace-summary")
    p.add_argument("--variant", choices=list(VARIANTS), default="e9", help="engine options (models/pi05/options.py)")
    args = p.parse_args(argv)
    fixtures, _ = load_fixtures(args.fixtures)
    engine = Pi05Engine.load(args.config, options=get_options(args.variant))
    return run(engine, fixtures, label=args.label, results_root=results_root)


if __name__ == "__main__":
    main()
