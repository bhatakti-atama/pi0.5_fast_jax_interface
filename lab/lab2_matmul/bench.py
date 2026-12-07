"""Lab 2 benchmark: our tiled matmul vs jnp.dot on π0.5's prefix and suffix shapes.

Run from lab/:   uv run python -m lab2_matmul.bench [--label sweep] [--quick]

Picks the kernel for the backend (gpu → matmul_gpu, tpu → matmul_tpu). For each
shape: XLA baseline, then a block sweep one axis at a time starting from the
kernel's defaults (keep the best value of each axis before sweeping the next).

The suffix matmul takes microseconds, so it's timed amortized: one jitted call
runs it on 16 *distinct* (input, weight) pairs (128 MB in total, far more than the
3080's 5 MB L2 cache, so every weight byte really comes from HBM) and the time
is divided by 16. Otherwise we'd be timing Python dispatch, not the kernel.
"""

from __future__ import annotations

import argparse
import functools
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # before JAX starts

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from common import kbench  # noqa: E402
from common.check import assert_close  # noqa: E402
from common.roofline import achieved, matmul_cost, peak_for  # noqa: E402
from lab2_matmul.matmul_gpu import matmul_gpu  # noqa: E402
from lab2_matmul.matmul_tpu import matmul_tpu  # noqa: E402
from lab2_matmul.ref import make_ab, matmul_ref  # noqa: E402
from lab2_matmul.shapes import LAB2_SHAPES  # noqa: E402

REPS = {"prefix_mlp": 1, "suffix_mlp": 16}

# Axis values to try, per backend and shape, in sweep order.
SWEEPS = {
    "gpu": {
        "prefix_mlp": {"bm": [16, 32, 64, 128], "bn": [32, 64, 128, 256], "bk": [32, 64, 128], "num_warps": [4, 8]},
        "suffix_mlp": {"bm": [16], "bn": [32, 64, 128, 256], "bk": [32, 64, 128], "num_warps": [4, 8]},
    },
    "tpu": {
        "prefix_mlp": {"bm": [128, 256, 512], "bn": [128, 256, 512, 1024], "bk": [256, 512, 1024, 2048]},
        "suffix_mlp": {"bm": [16], "bn": [128, 256, 512, 1024], "bk": [256, 512, 1024]},
    },
}
DEFAULTS = {"gpu": {"bm": 64, "bn": 128, "bk": 32, "num_warps": 4}, "tpu": {"bm": 256, "bn": 512, "bk": 512}}
QUICK = {"gpu": [{"bm": 64, "bn": 128, "bk": 32, "num_warps": 4}], "tpu": [{"bm": 256, "bn": 512, "bk": 512}]}


def _operands(mkn, reps):
    """`reps` independent (a, b) pairs. Each matmul gets its own input `a` too, not
    just its own weight: if all of them shared one `a`, XLA's dot-merger pass would
    concatenate every weight matrix into one big array first (a 128 MB copy, measured
    to make the XLA baseline look 2.4x slower). Distinct inputs are also realistic:
    every layer of a model sees different activations."""
    pairs = [make_ab(mkn, seed=100 + r) for r in range(reps)]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def _amortized(matmul):
    """A jitted fn(as_, bs) that runs `matmul` on every (a, b) pair and sums the
    outputs in f32 (the sum keeps XLA from discarding any matmul and costs ~nothing).

    With a single pair it returns the matmul's own bf16 output instead. Otherwise
    XLA folds the f32 convert into its gemm (writing f32 directly) while a Pallas
    kernel needs a separate convert pass over its output: for the 968×16384 prefix
    output that biased the comparison against Pallas by ~0.06–0.1 ms."""

    @jax.jit
    def run(as_, bs):
        if len(as_) == 1:
            return matmul(as_[0], bs[0])
        outs = [matmul(a, b).astype(jnp.float32) for a, b in zip(as_, bs)]
        return functools.reduce(lambda x, y: x + y, outs)

    return run


def _fmt(name, timing, ach):
    pct_bw = "-" if ach["pct_peak_bw"] is None else f"{ach['pct_peak_bw']:5.1f}%"
    pct_fl = "-" if ach["pct_peak_flops"] is None else f"{ach['pct_peak_flops']:5.1f}%"
    return (f"{name:>44}  p50 {timing['p50'] * 1e3:9.1f} us  p99 {timing['p99'] * 1e3:9.1f} us  "
            f"{ach['tflop_per_s']:6.1f} TFLOP/s ({pct_fl})  {ach['gb_per_s']:7.1f} GB/s ({pct_bw})")


def bench_shape(name, backend, peak, iters, quick):
    m, k, n = LAB2_SHAPES[name]
    reps = REPS[name]
    cost = matmul_cost(m, k, n)  # real M: padding rows are waste we pay for, not useful work
    kernel = matmul_gpu if backend == "gpu" else matmul_tpu

    as_, bs = _operands((m, k, n), reps)
    ref = jax.block_until_ready(sum(matmul_ref(a, b, dtype=jnp.float32) for a, b in zip(as_, bs)))

    def check(out):
        assert_close(out, ref)

    ideal = f", ideal {cost.ideal_ms(peak) * 1e3:.1f} us" if peak else ""
    print(f"== {name} ({m}x{k}) @ ({k}x{n}), intensity {cost.intensity:.0f} FLOP/byte, reps {reps}{ideal}")

    xla_mm = lambda a, b: jnp.dot(a, b, preferred_element_type=jnp.float32).astype(jnp.bfloat16)  # noqa: E731
    xla_run = _amortized(xla_mm)
    xla_t = kbench.bench(lambda: xla_run(as_, bs), iters=iters, reps=reps)
    xla = {"timing": xla_t, "achieved": achieved(cost, xla_t["p50"], peak)}
    print(_fmt("XLA jnp.dot", xla_t, xla["achieved"]))

    def make(cfg):
        run = _amortized(functools.partial(kernel, **cfg))
        return lambda: run(as_, bs)

    def run(cfgs):
        out = kbench.sweep(cfgs, make, iters=iters, reps=reps, check=check)
        for r in out:
            label = " ".join(f"{key}={v}" for key, v in r["config"].items())
            if r["status"] == "ok":
                r["achieved"] = achieved(cost, r["timing"]["p50"], peak)
                r["pct_of_xla"] = 100 * xla_t["p50"] / r["timing"]["p50"]
                print(_fmt(label, r["timing"], r["achieved"]) + f"  {r['pct_of_xla']:5.1f}% of XLA speed")
            else:
                print(f"{label:>44}  {r['status']}: {r['error']}")
        return out

    if quick:
        results = run(QUICK[backend])
    else:
        # One axis at a time: sweep it with the others fixed, keep its best value, move on.
        current = dict(DEFAULTS[backend])
        results = []
        for axis, values in SWEEPS[backend][name].items():
            batch = run([{**current, axis: v} for v in values])
            results += batch
            ok = [r for r in batch if r["status"] == "ok"]
            if ok:
                current = min(ok, key=lambda r: r["timing"]["p50"])["config"]
    ok = [r for r in results if r["status"] == "ok"]
    best = min(ok, key=lambda r: r["timing"]["p50"]) if ok else None
    if best:
        print(f"   best {best['config']}: {best['pct_of_xla']:.1f}% of XLA speed")
    return {"xla": xla, "sweep": results, "best": best, "reps": reps,
            "cost": {"flops": cost.flops, "bytes": cost.bytes, "intensity": cost.intensity}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", default="sweep")
    ap.add_argument("--quick", action="store_true", help="one config per shape, 10 iters: a smoke run, not a result")
    args = ap.parse_args(argv)

    dev = jax.devices()[0]
    backend = jax.default_backend()
    if backend not in ("gpu", "tpu"):
        raise SystemExit(f"Lab 2 benchmarks need a GPU or TPU, got {backend}")
    peak = peak_for(dev.device_kind)
    iters = 10 if args.quick else 100
    print(f"{dev.device_kind} ({backend})")
    results = {name: bench_shape(name, backend, peak, iters, args.quick) for name in LAB2_SHAPES}
    path = kbench.save(
        "lab2-matmul",
        args.label + ("-quick" if args.quick else ""),
        results,
        {"shapes": {name: list(s) for name, s in LAB2_SHAPES.items()},
         "dtypes": {"a": "bfloat16", "b": "bfloat16", "out": "bfloat16", "accumulate": "float32"},
         "block_sizes": {name: [r["config"] for r in res["sweep"]] for name, res in results.items()},
         "reps": REPS, "iters": iters, "kernel": "matmul_gpu" if backend == "gpu" else "matmul_tpu"},
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
