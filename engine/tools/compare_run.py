"""Compare your reproduction sweep with the committed numbers.

engine/colab/reproduce.sh runs `bench.sweep --variants e0 e2 e3 e9 e0 --label reproduce-sweep`, which
writes results/phase3/<device>-<config>-reproduce-sweep.json. This prints, per variant, your p50 next to
the committed one, and each variant's speedup over E0 within your own run.

Device times only compare on the same TPU type (benchmark rule 7). On another TPU the committed column
is shown for reference only, and the within-run speedups are the result.

Run from engine/:  python -m tools.compare_run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.showcase import device_result

COMMITTED_DEVICE = "TPU v5 lite"  # every committed number is from a TPU v5e-1


def _committed_p50(results_root: Path, config: str, variant: str) -> float | None:
    try:
        return device_result(results_root, "phase3", config, variant)["num_steps_10"]["p50"]
    except FileNotFoundError:
        return None


def report(run: dict, results_root: Path) -> str:
    meta, res = run["metadata"], run["results"]
    config, device = meta["config"], meta["device_kind"]
    variants = res["variants"]
    base = variants["e0"]["num_steps_10"]["p50"]
    lines = [f"{config}: your run on {device}"]
    if device != COMMITTED_DEVICE:
        lines.append(f"  not comparable: committed numbers are from {COMMITTED_DEVICE}, your run is on {device}. "
                     "Compare the speedups within your run.")
    lines.append(f"  {'variant':<11}{'your p50':>10}{'committed':>11}{'vs e0':>8}  parity")
    for name, v in variants.items():
        p50 = v["num_steps_10"]["p50"]
        ref = _committed_p50(results_root, config, name.removesuffix("_repeat"))
        ref_s = f"{ref:.2f}" if ref is not None else "-"
        lines.append(f"  {name:<11}{p50:>10.2f}{ref_s:>11}{base / p50:>7.2f}×  {'PASS' if v['passed'] else 'FAIL'}")
    if res.get("baseline_spread_ms") is not None:
        lines.append(f"  run-to-run spread (e0 twice): {res['baseline_spread_ms']:.3f} ms")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("../results"), help="where the sweep wrote its files")
    p.add_argument("--results", type=Path, default=Path("../results"), help="the committed results")
    args = p.parse_args(argv)
    paths = sorted((args.runs / "phase3").glob("*-reproduce-sweep.json"))
    if not paths:
        raise SystemExit(f"no *-reproduce-sweep.json under {args.runs / 'phase3'}: run engine/colab/reproduce.sh first")
    for path in paths:
        print(report(json.loads(path.read_text()), args.results))
        print()


if __name__ == "__main__":
    main()
