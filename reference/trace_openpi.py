"""Record a profiler trace of 5 steady-state π0.5 inferences.

Run:
  uv run --project third_party/openpi python reference/trace_openpi.py --config pi05_libero \
      --fixtures results/fixtures/pi05_libero/gpu --out results/phase1/traces/gpu-pi05_libero

A trace is a timeline of every kernel the GPU/TPU ran and for how long (primer §3.5).
View it by uploading <out>/plugins/profile/*/*.trace.json.gz to https://ui.perfetto.dev,
or summarize it with reference/trace_summary.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import openpi_runner  # first: sets XLA_PYTHON_CLIENT_PREALLOCATE before JAX starts
import jax
from fixtures import load_fixtures

_WARMUP = 6
_TRACED_CALLS = 5


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--fixtures", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)

    fixtures, _ = load_fixtures(args.fixtures)
    policy = openpi_runner.load_policy(args.config)
    call = openpi_runner.make_device_call(policy, fixtures[0].obs, fixtures[0].noise, num_steps=10)

    # Warm up first so compilation doesn't show up in the trace: we only want steady state.
    for _ in range(_WARMUP):
        jax.block_until_ready(call())

    args.out.mkdir(parents=True, exist_ok=True)
    with jax.profiler.trace(str(args.out), create_perfetto_trace=True):
        for i in range(_TRACED_CALLS):
            # Named spans make each inference easy to find on the timeline.
            with jax.profiler.TraceAnnotation(f"infer_{i}"):
                jax.block_until_ready(call())

    print(f"trace written under {args.out}")
    print("view: upload the *.trace.json.gz file to https://ui.perfetto.dev")
    return args.out


if __name__ == "__main__":
    main()
