"""Lossless check (spec §7.3): engine actions vs openpi's, from the same device type, within the noise floor.

Run from engine/:
  uv run python -m bench.parity --config pi05_libero --fixtures ../results/fixtures/pi05_libero/cpu \
      --floor ../results/phase1/noise-floor-pi05_libero-cpu-vs-tpu.json --label e0-cpu

Every fixture goes through the engine's own preprocessing and model, so both are checked.
The comparison is on model-space actions (before un-normalizing), like Phase 1's noise floor.
Passing means: the worst max_abs and worst rel_l2 over all fixtures are no larger than the
floor's worst values (how far openpi itself disagrees between CPU and TPU). Exit code 1 on failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax

import models.pi05  # noqa: F401  (puts reference/ on sys.path)
from benchlib import collect_metadata, result_path, write_result
from fixtures import load_fixtures
from metrics import compare_sets
from models.pi05.engine import Pi05Engine
from models.pi05.options import VARIANTS, get_options


def run(argv: list[str] | None = None, results_root: Path = Path("../results")) -> tuple[int, Path]:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--fixtures", required=True, type=Path, help="openpi's fixtures from the same device type")
    p.add_argument("--floor", required=True, type=Path, help="noise-floor JSON giving the tolerance")
    p.add_argument("--label", required=True)
    p.add_argument("--variant", choices=list(VARIANTS), default="e9", help="engine options (models/pi05/options.py)")
    args = p.parse_args(argv)

    fixtures, fx_meta = load_fixtures(args.fixtures)
    floor = json.loads(args.floor.read_text())["results"]
    tolerance = {"max_abs": floor["worst_max_abs"], "rel_l2": floor["worst_rel_l2"]}

    engine = Pi05Engine.load(args.config, options=get_options(args.variant))
    ours, theirs = {}, {}
    buckets = set()
    for f in fixtures:
        inp = engine.preprocessor.inputs(f.obs)
        buckets.add(engine.bucket_for(inp))  # E3: which prompt lengths the fixtures exercised
        ours[f.id] = engine.model_actions(inp, f.noise)
        theirs[f.id] = f.model_actions
        print(f"{f.id} done", flush=True)

    cmp = compare_sets(ours, theirs)
    passed = cmp["worst_max_abs"] <= tolerance["max_abs"] and cmp["worst_rel_l2"] <= tolerance["rel_l2"]
    results = {"passed": passed, "tolerance": tolerance, **cmp}
    meta = {**collect_metadata(args.config, f"parity-{args.label}"), "variant": args.variant, "fixtures": str(args.fixtures),
            "fixtures_meta": fx_meta, "floor": str(args.floor),
            "buckets_used": None if buckets == {None} else sorted(buckets)}
    path = write_result(
        result_path("phase3", jax.devices()[0].device_kind, args.config, f"parity-{args.label}", root=results_root),
        results, meta,
    )
    print(f"{'PASS' if passed else 'FAIL'}: worst max_abs {cmp['worst_max_abs']:.5f} (floor {tolerance['max_abs']:.5f}), "
          f"worst rel_l2 {cmp['worst_rel_l2']:.5f} (floor {tolerance['rel_l2']:.5f})")
    print(f"wrote {path}")
    return (0 if passed else 1), path


def main(argv: list[str] | None = None) -> None:
    code, _ = run(argv)
    sys.exit(code)


if __name__ == "__main__":
    main()
