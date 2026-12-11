"""Use the engine: load a config, compile everything once, then get actions for an observation.

Run from engine/:
  uv run python -m examples.run_engine --config pi05_libero

The first run downloads the openpi checkpoint (~12 GB) to ~/.cache/openpi. It's meant for a TPU (see the
README's Colab notebook); on a CPU it still works, but each call takes seconds and loading needs ~10 GB RAM.
The observation is a recorded LIBERO frame from results/fixtures, so no robot is needed.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import models.pi05  # noqa: F401  (puts reference/ on sys.path)
from fixtures import load_fixtures
from models.pi05.engine import Pi05Engine


def run(engine: Pi05Engine, obs: dict, noise: np.ndarray, repeats: int = 5) -> tuple[np.ndarray, list[float]]:
    """Call the engine `repeats` times on one observation; returns the robot actions and each call's ms.

    `noise` is the flow-matching starting point, [action_horizon, 32]. A robot would draw a fresh one per
    call (np.random.default_rng().standard_normal(...)); a fixed one gives repeatable actions.
    """
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        actions = engine.infer(obs, noise)  # numpy in → numpy robot actions out
        times.append((time.perf_counter() - t0) * 1e3)
    return actions, times


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="pi05_libero", choices=["pi05_libero", "pi05_droid"])
    p.add_argument("--fixtures", type=Path, default=None, help="default: ../results/fixtures/<config>/tpu")
    args = p.parse_args(argv)
    fixtures, _ = load_fixtures(args.fixtures or Path(f"../results/fixtures/{args.config}/tpu"))

    engine = Pi05Engine.load(args.config)  # E9, the default options
    print(f"warmup (compiles every prompt bucket once): {engine.warmup():.0f} ms")
    actions, ms = run(engine, fixtures[0].obs, fixtures[0].noise)
    print(f"actions {actions.shape}, first row {np.round(actions[0], 3)}")
    print("end-to-end ms per call: " + ", ".join(f"{t:.1f}" for t in ms))


if __name__ == "__main__":
    main()
