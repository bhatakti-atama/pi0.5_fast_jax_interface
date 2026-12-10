"""Benchmark the engine with the Phase 1 protocol (spec §6, `benchmark` skill), so E0 lines up with openpi's baseline.

Run from engine/ (on Colab: through engine/colab/run_engine_tpu.sh):
  uv run python -m bench.bench_engine --config pi05_libero --fixtures ../results/fixtures/pi05_libero/tpu

The result keys match reference/bench_openpi.py:
- warmup: `engine.warmup` compiles every program first (with E3, one per prompt bucket and
  step count), timed as `warmup_ms`, so no compile ever lands in a timed loop;
- device view: inputs placed on the device once; num_steps=10 and num_steps=1, each with
  its first call (already compiled) timed separately, then 5 warmup calls, then `iters` timed calls;
  the stage split (prefix vs per denoising step) comes from the two p50s;
- per bucket (E3 only): the 10-step device time at every bucket from the fixture's own up to
  the longest, i.e. what each extra block of padded tokens costs;
- end-to-end view: numpy observation in → numpy robot actions out, cycling through all fixtures.
Plus `ideal` (spec §4.2's roofline estimate for this TPU) and `load_ms` (checkpoint load time).
"""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import jax

import models.pi05  # noqa: F401  (puts reference/ on sys.path)
from benchlib import collect_metadata, result_path, stage_split, summarize_ms, time_calls, write_result
from fixtures import Fixture, load_fixtures
from models.pi05.compile_cache import enable_compile_cache
from models.pi05.engine import Pi05Engine
from models.pi05.options import VARIANTS, get_options, name_of

_WARMUP = 6  # 1 compile call + 5 warmup calls (benchlib.time_calls convention)

# Spec §4.2 ideal times (prefix compute-bound, 10 suffix steps memory-bound), in ms. They were
# estimated for pi05_libero only; other configs report None rather than a borrowed number.
_IDEAL = {("TPU v5 lite", "pi05_libero"): (23.0, 8.0), ("TPU v6 lite", "pi05_libero"): (5.0, 4.0)}


def ideal_for(device_kind: str, config: str, total_p50_ms: float) -> dict:
    if (device_kind, config) not in _IDEAL:
        return {"prefix_ms": None, "suffix_total_ms": None, "total_ms": None, "measured_over_ideal": None}
    prefix, suffix = _IDEAL[(device_kind, config)]
    total = prefix + suffix
    return {"prefix_ms": prefix, "suffix_total_ms": suffix, "total_ms": total, "measured_over_ideal": total_p50_ms / total}


def device_view(engine: Pi05Engine, fixture: Fixture, num_steps: int, iters: int,
                bucket: int | None = None) -> tuple[dict, float]:
    call = engine.device_call(engine.preprocessor.inputs(fixture.obs), fixture.noise, num_steps=num_steps,
                              bucket=bucket)
    # Without a prior warmup the first call compiles (once per num_steps and input shape): a robot
    # pays it at startup, not per request. After engine.warmup it's just the first run.
    start = time.perf_counter()
    jax.block_until_ready(call())
    first_ms = (time.perf_counter() - start) * 1000.0
    return summarize_ms(time_calls(call, warmup=_WARMUP - 1, iters=iters)), first_ms


def _peak_memory_bytes() -> int | None:
    stats = jax.devices()[0].memory_stats()  # None on the CPU backend
    return None if stats is None else stats.get("peak_bytes_in_use")


def run(engine: Pi05Engine, fixtures: list[Fixture], *, iters: int, label: str, results_root: Path,
        load_ms: float | None = None, compile_cache_dir: str | None = None) -> Path:
    # Compile everything up front, as a robot would at startup. With E3 a request can land in any
    # bucket, and a compile inside a timed loop would swamp the numbers.
    warmup_ms = engine.warmup(num_steps=(10, 1))
    s10, first10 = device_view(engine, fixtures[0], num_steps=10, iters=iters)
    s1, first1 = device_view(engine, fixtures[0], num_steps=1, iters=iters)
    bucket = engine.bucket_for(engine.preprocessor.inputs(fixtures[0].obs))
    per_bucket = None
    if bucket is not None:
        # The same request forced into each larger bucket: how latency grows with padded length,
        # the evidence for (or against) the bucket sizes.
        per_bucket = [{"bucket": b, "num_steps_10": device_view(engine, fixtures[0], 10, iters, bucket=b)[0]}
                      for b in engine.cfg.token_buckets if b >= bucket]

    # End to end: engine.infer returns numpy, which already waited for the device, so no extra block.
    cycle = itertools.cycle(fixtures)

    def e2e():
        f = next(cycle)
        return engine.infer(f.obs, f.noise)

    e2e_samples = time_calls(e2e, warmup=_WARMUP, iters=iters, block=lambda r: r)

    device_kind = jax.devices()[0].device_kind
    results = {
        "device": {
            "num_steps_10": s10,
            "num_steps_1": s1,
            "stage_split": stage_split(s1["p50"], s10["p50"]),
            # Measured after warmup, so not a compile time (the compile cost is warmup_ms).
            "first_call_after_warmup_ms": {"num_steps_10": first10, "num_steps_1": first1},
            "fixture": fixtures[0].id,
            "bucket": bucket,  # the prompt length the fixture ran at (None: no prompt buckets)
        },
        "warmup_ms": warmup_ms,
        "per_bucket": per_bucket,
        "end_to_end": summarize_ms(e2e_samples),
        "peak_memory_bytes": _peak_memory_bytes(),
        "ideal": ideal_for(device_kind, engine.cfg.name, s10["p50"]),
        "load_ms": load_ms,
        "compile_cache_dir": compile_cache_dir,  # set: warmup_ms may be mostly cache loads, not compiles
    }
    path = write_result(
        result_path("phase3", device_kind, engine.cfg.name, label, root=results_root),
        results,
        {**collect_metadata(engine.cfg.name, label), "variant": name_of(engine.options)},
    )
    split = results["device"]["stage_split"]
    print(f"device p50/p99 (10 steps): {s10['p50']:.2f} / {s10['p99']:.2f} ms")
    print(f"prefix ~{split['prefix_ms']:.2f} ms, per step ~{split['per_step_ms']:.3f} ms")
    print(f"end-to-end p50/p99: {results['end_to_end']['p50']:.2f} / {results['end_to_end']['p99']:.2f} ms")
    print(f"warmup (compile every program): {warmup_ms:.0f} ms")
    if per_bucket is not None:
        print(f"bucket used: {bucket} tokens")
        for e in per_bucket:
            print(f"  bucket {e['bucket']:>4}: device p50 {e['num_steps_10']['p50']:.2f} ms")
    print(f"wrote {path}")
    return path


def main(argv: list[str] | None = None, results_root: Path = Path("../results")) -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--fixtures", required=True, type=Path)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--label", default="e3")
    p.add_argument("--variant", choices=list(VARIANTS), default="e3", help="engine options (models/pi05/options.py)")
    p.add_argument("--compile-cache", type=Path, default=None, help="persistent compilation cache directory (opt-in)")
    args = p.parse_args(argv)
    cache_dir = None if args.compile_cache is None else str(enable_compile_cache(args.compile_cache))

    fixtures, _ = load_fixtures(args.fixtures)
    start = time.perf_counter()
    engine = Pi05Engine.load(args.config, options=get_options(args.variant))
    jax.block_until_ready(engine.params)
    load_ms = (time.perf_counter() - start) * 1000.0
    return run(engine, fixtures, iters=args.iters, label=args.label, results_root=results_root, load_ms=load_ms,
               compile_cache_dir=cache_dir)


if __name__ == "__main__":
    main()
