"""Lab 1 benchmark: the fused gelu kernel vs XLA, plus a block-size sweep.

Run from lab/:   uv run python -m lab1_elementwise.bench [--label sweep] [--quick]

Device view (spec §6): inputs are already on the device; we time only the
jitted call. Every sweep config's output is checked against the reference
before it is timed (common.kbench.sweep), so a wrong-but-fast block never
becomes a result.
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
from common.roofline import achieved, elementwise_cost, peak_for  # noqa: E402
from lab1_elementwise.kernel import FLOPS_PER_ELEM, LAB1_SHAPE, gelu_affine  # noqa: E402
from lab1_elementwise.ref import gelu_affine_ref, make_inputs  # noqa: E402

ROWS_SWEEP = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
COLS_SWEEP = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]


def tpu_block_supported(br: int, bc: int) -> bool:
    """TPU bf16 tiles are (16 rows, 128 lanes); smaller blocks aren't valid Mosaic blocks."""
    return br >= 16 and bc >= 128


def _row(name, timing, ach):
    pct = "-" if ach["pct_peak_bw"] is None else f"{ach['pct_peak_bw']:5.1f}%"
    return f"{name:>16}  p50 {timing['p50']:8.3f} ms  p99 {timing['p99']:8.3f} ms  {ach['gb_per_s']:7.1f} GB/s  {pct} of peak BW"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", default="sweep")
    ap.add_argument("--quick", action="store_true", help="3 configs, 10 iters: a smoke run, not a result")
    args = ap.parse_args(argv)

    dev = jax.devices()[0]
    backend = jax.default_backend()
    peak = peak_for(dev.device_kind)
    iters = 10 if args.quick else 100
    rows, cols = LAB1_SHAPE
    cost = elementwise_cost(rows * cols, in_bytes=2, out_bytes=2, flops_per_elem=FLOPS_PER_ELEM)
    print(f"{dev.device_kind} ({backend}), shape {LAB1_SHAPE} bf16, {cost.bytes / 1e6:.0f} MB moved per call, "
          f"ideal {cost.ideal_ms(peak):.3f} ms" if peak else f"{dev.device_kind}: no peak numbers known")

    x, s, b = make_inputs(LAB1_SHAPE, seed=0)
    ref_f32 = jax.block_until_ready(gelu_affine_ref(x, s, b, dtype=jnp.float32))

    def check(out):
        assert_close(out, ref_f32)

    # XLA baseline: the same math written in plain jnp; XLA fuses it into one kernel itself.
    xla_fn = jax.jit(gelu_affine_ref)
    xla_timing = kbench.bench(lambda: xla_fn(x, s, b), iters=iters)
    xla = {"timing": xla_timing, "achieved": achieved(cost, xla_timing["p50"], peak)}
    print(_row("XLA", xla_timing, xla["achieved"]))

    def make(config):
        fn = functools.partial(gelu_affine, block=(config["br"], config["bc"]))
        return lambda: fn(x, s, b)

    def run(configs):
        out = []
        for c in configs:
            if backend == "tpu" and not tpu_block_supported(c["br"], c["bc"]):
                out.append({"config": c, "status": "skipped", "error": "TPU bf16 blocks need >= 16 rows and >= 128 columns"})
                continue
            (r,) = kbench.sweep([c], make, iters=iters, check=check)
            if r["status"] == "ok":
                r["achieved"] = achieved(cost, r["timing"]["p50"], peak)
                print(_row(f"({c['br']}, {c['bc']})", r["timing"], r["achieved"]))
            else:
                print(f"{str((c['br'], c['bc'])):>16}  {r['status']}: {r['error']}")
            out.append(r)
        return out

    def best_of(results):
        ok = [r for r in results if r["status"] == "ok"]
        return min(ok, key=lambda r: r["timing"]["p50"]) if ok else None

    if args.quick:
        sweep = run([{"br": 16, "bc": 1024}, {"br": 32, "bc": 1024}, {"br": 64, "bc": 1024}])
    else:
        print("-- rows sweep (bc = 1024)")
        rows_sweep = run([{"br": br, "bc": 1024} for br in ROWS_SWEEP])
        best_rows = best_of(rows_sweep)
        br = best_rows["config"]["br"] if best_rows else 32
        print(f"-- cols sweep (br = {br})")
        sweep = rows_sweep + run([{"br": br, "bc": bc} for bc in COLS_SWEEP if bc != 1024])

    best = best_of(sweep)
    if best:
        print(f"best block {(best['config']['br'], best['config']['bc'])}: "
              f"{best['achieved']['gb_per_s']:.1f} GB/s vs XLA {xla['achieved']['gb_per_s']:.1f} GB/s")
    path = kbench.save(
        "lab1-gelu",
        args.label + ("-quick" if args.quick else ""),
        {"xla": xla, "sweep": sweep, "best": best, "cost": {"flops": cost.flops, "bytes": cost.bytes}},
        {"shapes": {"x": list(LAB1_SHAPE), "scale": [1, cols], "bias": [1, cols]},
         "dtypes": {"x": "bfloat16", "out": "bfloat16", "compute": "float32"},
         "block_sizes": [r["config"] for r in sweep], "reps": 1, "iters": iters},
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
