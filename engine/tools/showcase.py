"""The README's results table and latency chart, generated from the committed result files.

Nothing in the README's results is typed by hand: this reads results/phase1 and results/phase3 and writes
docs/assets/results-table.md and docs/assets/latency-{light,dark}.svg. tests/test_showcase.py fails if the
README's table differs from what this generates, so a new result can't silently leave a stale number.

Run from engine/:  uv run --extra charts python -m tools.showcase
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

DEVICE = "tpu-v5-lite"  # every number in the table is from a TPU v5e-1 (device_kind "TPU v5 lite")

# (label, results subfolder, file label): each step's main benchmark file, in roadmap order.
STEPS: list[tuple[str, str, str]] = [
    ("openpi (stock, JAX 0.5.3)", "phase1", "baseline"),
    ("E0 parity engine", "phase3", "e0"),
    ("E2 skip empty camera", "phase3", "e2"),
    ("E3 prompt buckets", "phase3", "e3"),
    ("E9 precomputed adaRMS", "phase3", "e9"),
]
TARGET_MS = 30.0


class Row(NamedTuple):
    label: str
    libero_p50: float
    libero_p99: float
    droid_p50: float
    droid_p99: float
    prefix_ms: float  # libero, from the benchmark's 10-step vs 1-step split
    per_step_ms: float  # libero


def device_result(results_root: Path, phase: str, config: str, label: str) -> dict:
    path = results_root / phase / f"{DEVICE}-{config}-{label}.json"
    return json.loads(path.read_text())["results"]["device"]


def load_rows(results_root: Path) -> list[Row]:
    rows = []
    for label, phase, file_label in STEPS:
        lib = device_result(results_root, phase, "pi05_libero", file_label)
        dro = device_result(results_root, phase, "pi05_droid", file_label)
        rows.append(Row(label, lib["num_steps_10"]["p50"], lib["num_steps_10"]["p99"],
                        dro["num_steps_10"]["p50"], dro["num_steps_10"]["p99"],
                        lib["stage_split"]["prefix_ms"], lib["stage_split"]["per_step_ms"]))
    return rows


def results_table_md(rows: list[Row]) -> str:
    base = rows[0].libero_p50
    lines = ["| Step | `pi05_libero` p50 / p99 | `pi05_droid` p50 / p99 | Speedup vs openpi (libero) |",
             "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r.label} | {r.libero_p50:.2f} / {r.libero_p99:.2f} ms | "
                     f"{r.droid_p50:.2f} / {r.droid_p99:.2f} ms | {base / r.libero_p50:.2f}× |")
    return "\n".join(lines) + "\n"


# Colors: the dataviz skill's reference palette, slots 1 (blue) and 2 (orange), validated for both
# modes with its validate_palette.js. Light orange is just under 3:1 on white, so every bar carries a
# visible total label and the README's table is the chart's table view.
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  prefix="#257de0", steps="#f47230"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 prefix="#338ced", steps="#e76624"),
}


def render_chart(rows: list[Row], path: Path, mode: str = "light") -> None:
    """Horizontal stacked bars (libero, device p50): the prefix, then the 10 denoising steps."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = THEMES[mode]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.fonttype": "none",
                         "svg.hashsalt": "pi05"})  # text stays text; ids stable, so the SVG diffs cleanly
    fig, ax = plt.subplots(figsize=(9, 3.9), dpi=100)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])

    ys = list(range(len(rows)))[::-1]  # first step on top
    prefix = [r.prefix_ms for r in rows]
    steps = [r.libero_p50 - r.prefix_ms for r in rows]  # the 10 steps' share of the measured p50
    h = 0.56
    # A 2 px surface-coloured edge separates the two segments (and keeps them distinct without color).
    ax.barh(ys, prefix, height=h, color=t["prefix"], edgecolor=t["surface"], linewidth=2,
            label="Prefix: images + prompt (once)")
    ax.barh(ys, steps, left=prefix, height=h, color=t["steps"], edgecolor=t["surface"], linewidth=2,
            label="10 denoising steps")
    for y, r in zip(ys, rows):
        ax.text(r.libero_p50 + 0.8, y, f"{r.libero_p50:.1f} ms", va="center", ha="left", color=t["ink"],
                fontsize=11, fontweight="bold", zorder=4,
                bbox=dict(facecolor=t["surface"], edgecolor="none", pad=1.5))  # sits over the target line

    ax.axvline(TARGET_MS, color=t["ink2"], linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
    ax.text(TARGET_MS + 0.6, len(rows) - 0.4, "target ≤ 30 ms", color=t["ink2"], ha="left", va="bottom", fontsize=10)

    ax.set_yticks(ys, [r.label for r in rows], color=t["ink"])
    ax.set_xlim(0, 62)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("Device time per inference, p50 (ms) · TPU v5e-1, pi05_libero, batch 1", color=t["ink2"])
    ax.tick_params(axis="x", colors=t["ink2"])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    leg = ax.legend(loc="lower right", frameon=False, fontsize=10)
    for txt in leg.get_texts():
        txt.set_color(t["ink"])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", facecolor=t["surface"], metadata={"Date": None})
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("../results"))
    p.add_argument("--out", type=Path, default=Path("../docs/assets"))
    args = p.parse_args(argv)
    rows = load_rows(args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results-table.md").write_text(results_table_md(rows))
    for mode in THEMES:
        render_chart(rows, args.out / f"latency-{mode}.svg", mode=mode)
    print(f"wrote {args.out}/results-table.md, latency-light.svg, latency-dark.svg")


if __name__ == "__main__":
    main()
