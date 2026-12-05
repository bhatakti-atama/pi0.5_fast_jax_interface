"""How far apart are two fixture sets that should agree? (e.g. openpi on GPU vs on TPU)

Run:
  uv run --project third_party/openpi python reference/noise_floor.py \
      --a results/fixtures/pi05_libero/tpu --b results/fixtures/pi05_libero/gpu --label gpu-vs-tpu

Two correct implementations never match bit for bit: different hardware rounds
floating-point numbers differently. The distance between openpi on two devices
is the "noise floor". Phase 3 uses it as the tolerance for lossless changes
(spec §7.3). The comparison only means something if both sets were built from
the same inputs and the same noise, so that's checked first.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchlib import write_result
from fixtures import load_fixtures, model_actions_by_id
from metrics import compare_sets


def _same_inputs(fa, fb) -> bool:
    if not np.array_equal(fa.noise, fb.noise) or fa.obs.keys() != fb.obs.keys():
        return False
    return all(np.array_equal(np.asarray(fa.obs[k]), np.asarray(fb.obs[k])) for k in fa.obs)


def main(argv: list[str] | None = None, results_root: Path = Path("results")) -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, type=Path)
    p.add_argument("--b", required=True, type=Path, help="the reference set")
    p.add_argument("--label", required=True)
    args = p.parse_args(argv)

    a, meta_a = load_fixtures(args.a)
    b, meta_b = load_fixtures(args.b)
    b_by_id = {f.id: f for f in b}
    for fa in a:
        fb = b_by_id.get(fa.id)
        if fb is None or not _same_inputs(fa, fb):
            raise ValueError(f"fixture {fa.id}: inputs or noise differ between the two sets; comparison is meaningless")

    results = compare_sets(model_actions_by_id(a), model_actions_by_id(b))
    config = meta_b.get("config", "unknown")
    path = write_result(
        results_root / "phase1" / f"noise-floor-{config}-{args.label}.json",
        results,
        {"a": str(args.a), "b": str(args.b), "a_meta": meta_a, "b_meta": meta_b, "label": args.label},
    )
    print(f"worst max_abs {results['worst_max_abs']:.6f}  worst rel_l2 {results['worst_rel_l2']:.6f}  "
          f"mean rel_l2 {results['mean_rel_l2']:.6f}")
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()
