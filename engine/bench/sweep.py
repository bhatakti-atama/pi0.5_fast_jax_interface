"""Compare engine variants in one process: parity and device timing for each, E0 first and last.

Run from engine/ (on Colab: through engine/colab/run_e3_tpu.sh):
  uv run python -m bench.sweep --config pi05_libero --fixtures ../results/fixtures/pi05_libero/tpu \
      --floor ../results/phase1/noise-floor-pi05_libero-cpu-vs-tpu.json

Why one process: benchmark rule 7 says each change is measured against the step before it in the same session,
on the same chip, with the same flags. Options change the compiled program but not the weights,
so the checkpoint is loaded once and every variant runs on the same device copy.

Why the baseline twice (the first variant, run again last): the gap between its two runs is this
session's own run-to-run noise. A variant's gain smaller than that gap isn't a measured gain.

A variant that fails parity is recorded and timed anyway; the exit code is 1 if any failed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax

import models.pi05  # noqa: F401  (puts reference/ on sys.path)
from bench.bench_engine import device_view
from benchlib import collect_metadata, result_path, stage_split, write_result
from fixtures import Fixture, load_fixtures
from metrics import compare_sets
from models.pi05.engine import Pi05Engine
from models.pi05.options import VARIANTS, get_options

DEFAULT_VARIANTS = ["e2", "e3", "e2"]


def _one(engine: Pi05Engine, fixtures: list[Fixture], tolerance: dict, iters: int) -> dict:
    # Timing first: parity runs the 10-step program, so after it the "first call" would time an
    # already-compiled program instead of the compile.
    s10, first10 = device_view(engine, fixtures[0], num_steps=10, iters=iters)
    s1, first1 = device_view(engine, fixtures[0], num_steps=1, iters=iters)
    ours = {f.id: engine.model_actions(engine.preprocessor.inputs(f.obs), f.noise) for f in fixtures}
    cmp = compare_sets(ours, {f.id: f.model_actions for f in fixtures})
    passed = cmp["worst_max_abs"] <= tolerance["max_abs"] and cmp["worst_rel_l2"] <= tolerance["rel_l2"]
    return {
        "passed": bool(passed),
        "worst_max_abs": cmp["worst_max_abs"],
        "worst_rel_l2": cmp["worst_rel_l2"],
        "num_steps_10": s10,
        "num_steps_1": s1,
        "stage_split": stage_split(s1["p50"], s10["p50"]),
        "first_call_ms": {"num_steps_10": first10, "num_steps_1": first1},
        "bucket": engine.bucket_for(engine.preprocessor.inputs(fixtures[0].obs)),  # None: no prompt buckets
    }


def all_passed(results: dict) -> bool:
    return all(v["passed"] for v in results["variants"].values())


def run(engine: Pi05Engine, fixtures: list[Fixture], floor: dict, *, variants: list[str], iters: int,
        label: str, results_root: Path) -> Path:
    out: dict[str, dict] = {}
    for name in variants:
        key = name if name not in out else f"{name}_repeat"
        v = _one(engine.with_options(get_options(name)), fixtures, floor, iters)
        out[key] = v
        s = v["stage_split"]
        print(f"{key}: parity {'PASS' if v['passed'] else 'FAIL'} (rel_l2 {v['worst_rel_l2']:.5f} / floor "
              f"{floor['rel_l2']:.5f})  device p50/p99 {v['num_steps_10']['p50']:.2f} / {v['num_steps_10']['p99']:.2f} ms  "
              f"prefix {s['prefix_ms']:.2f} ms  per step {s['per_step_ms']:.3f} ms", flush=True)

    base = variants[0]
    spread = abs(out[base]["num_steps_10"]["p50"] - out[f"{base}_repeat"]["num_steps_10"]["p50"]) \
        if f"{base}_repeat" in out else None
    results = {"variants": out, "baseline_spread_ms": spread, "tolerance": floor, "fixture": fixtures[0].id}
    device_kind = jax.devices()[0].device_kind
    path = write_result(result_path("phase3", device_kind, engine.cfg.name, label, root=results_root),
                        results, {**collect_metadata(engine.cfg.name, label), "variants": variants})
    if spread is not None:
        print(f"{base} run-to-run spread: {spread:.3f} ms")
    print(f"wrote {path}")
    return path


def main(argv: list[str] | None = None, results_root: Path = Path("../results")) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--fixtures", required=True, type=Path, help="openpi's fixtures from the same device type")
    p.add_argument("--floor", required=True, type=Path, help="noise-floor JSON giving the tolerance")
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--label", default="e3-sweep")
    # choices: a typo fails here, before the checkpoint load, not minutes later.
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=DEFAULT_VARIANTS)
    args = p.parse_args(argv)

    fixtures, _ = load_fixtures(args.fixtures)
    floor = json.loads(args.floor.read_text())["results"]
    tolerance = {"max_abs": floor["worst_max_abs"], "rel_l2": floor["worst_rel_l2"]}
    engine = Pi05Engine.load(args.config)
    path = run(engine, fixtures, tolerance, variants=args.variants, iters=args.iters, label=args.label,
               results_root=results_root)
    sys.exit(0 if all_passed(json.loads(path.read_text())["results"]) else 1)


if __name__ == "__main__":
    main()
