"""How fast does the chip stream bytes, and what does each call cost regardless of size?

Run from lab/:   uv run python -m probes.tpu_overhead [--label probe]

Times read-only column sums (plain XLA, no Pallas) over 128, 256 and 512 MiB and
fits a straight line: time = fixed + bytes / rate. The slope gives the rate at
which extra bytes stream; the intercept is a fixed cost every call pays
(launching the compiled program and collecting its result), whatever its size.
Three sizes instead of two, because a two-point difference is very sensitive to
noise (on a shared desktop GPU it gave a rate above the chip's peak).

Why it matters: a single timed call of a sub-millisecond kernel mostly measures
that fixed cost (Phase 2 found ~0.19 ms per call on a Colab v5e, from an
interactive run of this same probe; this script saves it properly).
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # before JAX starts

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from common import kbench  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", default="probe")
    args = ap.parse_args(argv)

    k = jax.random.key(0)
    x = jax.random.normal(k, (8192, 8192)).astype(jnp.bfloat16)  # 128 MiB
    xb = jax.random.normal(k, (16384, 8192)).astype(jnp.bfloat16)  # 256 MiB
    xc = jax.random.normal(k, (32768, 8192)).astype(jnp.bfloat16)  # 512 MiB
    s = jax.random.uniform(k, (1, 8192)).astype(jnp.bfloat16)
    a = jax.random.normal(k, (16, 8192)).astype(jnp.bfloat16)
    colsum = jax.jit(lambda x: x.astype(jnp.float32).sum(axis=0))
    cases = {
        "read_write_x_plus_s_128MiB": (jax.jit(lambda x, s: x + s), (x, s), 2 * x.nbytes),
        "read_only_colsum_128MiB": (colsum, (x,), x.nbytes),
        "read_only_colsum_256MiB": (colsum, (xb,), xb.nbytes),
        "read_only_colsum_512MiB": (colsum, (xc,), xc.nbytes),
        "matmul_16x8192_by_8192x8192": (
            jax.jit(lambda a, w: jnp.dot(a, w, preferred_element_type=jnp.float32)), (a, x), x.nbytes),
    }
    results = {}
    for name, (fn, fargs, nbytes) in cases.items():
        timing = kbench.bench(lambda fn=fn, fargs=fargs: fn(*fargs), iters=100)
        results[name] = {"timing": timing, "bytes": nbytes, "gb_per_s": nbytes / (timing["p50"] / 1e3) / 1e9}
        print(f"{name:32s} p50 {timing['p50']:.3f} ms  {results[name]['gb_per_s']:6.1f} GB/s")

    import numpy as np

    sizes = ["read_only_colsum_128MiB", "read_only_colsum_256MiB", "read_only_colsum_512MiB"]
    nb = np.array([results[n]["bytes"] for n in sizes], dtype=np.float64)
    ms = np.array([results[n]["timing"]["p50"] for n in sizes], dtype=np.float64)
    slope_ms_per_byte, fixed_ms = np.polyfit(nb, ms, 1)  # least-squares line through the 3 points
    extra_rate = 1e3 / slope_ms_per_byte  # bytes/s
    results["estimate"] = {"marginal_read_gb_per_s": extra_rate / 1e9, "fixed_cost_per_call_ms": float(fixed_ms),
                           "method": "least-squares line through read-only column sums at 128/256/512 MiB"}
    print(f"estimate: extra bytes stream at {extra_rate / 1e9:.0f} GB/s; fixed cost per call {fixed_ms:.3f} ms")
    path = kbench.save("overhead-probe", args.label, results,
                       {"shapes": {"x": [8192, 8192], "xb": [16384, 8192], "xc": [32768, 8192]}, "dtypes": {"x": "bfloat16"}, "reps": 1})
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
