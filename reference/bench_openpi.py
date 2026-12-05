"""Baseline latency of stock openpi π0.5, measured by the spec §6 protocol.

Run:
  uv run --project third_party/openpi python reference/bench_openpi.py \
      --config pi05_libero --fixtures results/fixtures/pi05_libero/gpu

Three measurements:
- device view: only the compiled model call, inputs already on the GPU/TPU
  (once with 10 denoising steps, once with 1, to split prefix vs per-step cost);
- end-to-end view: numpy observation in -> numpy actions out via policy.infer;
- openpi's own `policy_timing.infer_ms`, to check whether it really measures
  execution or just dispatch (design finding B7).
"""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import openpi_runner  # first: sets XLA_PYTHON_CLIENT_PREALLOCATE before JAX starts
import jax
from benchlib import collect_metadata, result_path, stage_split, summarize_ms, time_calls, write_result
from fixtures import load_fixtures

_WARMUP = 6  # 1 compile call + 5 warmup calls (spec §6)


def _device_view(policy, fixture, num_steps: int, iters: int) -> tuple[dict, float]:
    call = openpi_runner.make_device_call(policy, fixture.obs, fixture.noise, num_steps=num_steps)
    # Time-to-first-call is reported separately: it's mostly compilation (when
    # this num_steps value hasn't been compiled yet), which a robot pays once at startup.
    start = time.perf_counter()
    jax.block_until_ready(call())
    first_ms = (time.perf_counter() - start) * 1000.0
    return summarize_ms(time_calls(call, warmup=_WARMUP - 1, iters=iters)), first_ms


def main(argv: list[str] | None = None, results_root: Path = Path("results")) -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--fixtures", required=True, type=Path)
    p.add_argument("--iters", type=int, default=200)
    args = p.parse_args(argv)

    fixtures, _ = load_fixtures(args.fixtures)
    policy = openpi_runner.load_policy(args.config)

    s10, first10 = _device_view(policy, fixtures[0], num_steps=10, iters=args.iters)
    s1, first1 = _device_view(policy, fixtures[0], num_steps=1, iters=args.iters)

    # End-to-end: cycle through all fixtures. policy.infer returns numpy arrays,
    # which forces the device to finish, so no extra blocking is needed.
    cycle = itertools.cycle(fixtures)
    reported: list[float] = []

    def e2e():
        f = next(cycle)
        out = policy.infer(f.obs, noise=f.noise)
        reported.append(out["policy_timing"]["infer_ms"])
        return out

    e2e_samples = time_calls(e2e, warmup=_WARMUP, iters=args.iters, block=lambda r: r)
    reported = reported[_WARMUP:]  # same calls as the timed samples

    results = {
        "device": {
            "num_steps_10": s10,
            "num_steps_1": s1,
            "stage_split": stage_split(s1["p50"], s10["p50"]),
            "first_call_ms": {"num_steps_10": first10, "num_steps_1": first1},
            "fixture": fixtures[0].id,
        },
        "end_to_end": summarize_ms(e2e_samples),
        "openpi_reported_infer_ms": summarize_ms(reported),
        "peak_memory_bytes": openpi_runner.peak_memory_bytes(),
    }
    path = write_result(
        result_path("phase1", jax.devices()[0].device_kind, args.config, "baseline", root=results_root),
        results,
        collect_metadata(args.config, "baseline"),
    )
    d = results["device"]
    print(f"device p50/p99 (10 steps): {s10['p50']:.1f} / {s10['p99']:.1f} ms")
    print(f"prefix ~{d['stage_split']['prefix_ms']:.1f} ms, per step ~{d['stage_split']['per_step_ms']:.2f} ms")
    print(f"end-to-end p50/p99: {results['end_to_end']['p50']:.1f} / {results['end_to_end']['p99']:.1f} ms")
    print(f"openpi reported infer_ms p50: {results['openpi_reported_infer_ms']['p50']:.1f} ms")
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()
