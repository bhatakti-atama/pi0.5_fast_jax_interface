---
name: benchmark
description: Use before timing anything in this project — openpi baselines, engine changes, Pallas lab kernels — or before claiming a speedup or regression. Defines the measurement protocol, required metadata and result-file format.
---

# Benchmarking protocol

Source of truth: spec §6 (`docs/superpowers/specs/2026-12-04-pi05-tpu-inference-engine-design.md`).
The rules below are non-negotiable. A number measured any other way doesn't go in results or write-ups.

## Rules

1. **Separate compile from steady state.** Report time-to-first-call separately, then discard the first call
   plus ≥5 warmup calls.
2. **Block inside the timer.** Each timed call ends with `jax.block_until_ready(out)`. Use `time.perf_counter`.
3. **≥200 timed calls** for model-level runs (≥50 for kernel microbenchmarks). Report p50, p90, p99, max, mean in ms.
4. **Fixed inputs.** Golden fixtures and fixed noise. Same shapes every call; a new shape is a recompile, not a sample.
   Never reuse donated buffers across calls.
5. **Name the view:** *device* (inputs already on device, jitted call only) or *end-to-end* (numpy in → numpy out).
6. **Stage split** for π0.5: time `num_steps=1` and `num_steps=10`; per_step = (t10 − t1)/9, prefix = t1 − per_step.
   Warm up each variant separately.
7. **One change at a time.** Compare against the previous step on the same device, JAX version and flags.
   A difference smaller than the run-to-run spread (rerun the baseline to measure it) is noise, not a result.
8. **Clean device.** Nothing else on the GPU/TPU (`nvidia-smi` on the 3080). On the 3080 set
   `XLA_PYTHON_CLIENT_PREALLOCATE=false`. **Timing runs on the Colab TPU only** while the project's 3080 has
   faulty VRAM (2026-12-07); 3080 numbers already recorded are timing-only and output-checked.
9. **Compare to the roofline.** Every reported number sits next to its ideal (primer §2.5 / spec §4.2) as measured ÷ ideal.
10. **Small kernels: beware the fixed per-call cost.** On the Colab v5e each call pays ~0.19 ms to launch
    and collect (Phase 2). A single blocked call of a sub-millisecond kernel mostly measures that. Use
    differences of two sizes, many reps per timed call, or on-device profiler times.
11. **Amortized timing needs independent inputs.** If repeated ops share an operand, XLA may merge them
    (Phase 2: the dot merger copied 128 MB of weights). Give each rep its own inputs, and read the compiled
    HLO before believing a big win over XLA.

## Metadata saved with every result

device kind, platform, JAX + jaxlib version, project commit, openpi commit, config/kernel name, shapes, dtypes,
block sizes (kernels), `XLA_FLAGS`, `LIBTPU_INIT_ARGS` (TPU), UTC date, label.

## Where results go

`results/<phase>/<device-slug>-<config-or-kernel>-<label>.json`, as `{"metadata": {...}, "results": {...}}`.
Phase 1 helpers live in `reference/benchlib.py` (`time_calls`, `summarize_ms`, `stage_split`,
`collect_metadata`, `write_result`). Reuse them or match their behavior, and don't write a second timing loop.

## Reporting

When telling the user a number: the view, p50 and p99, the device, the comparison point, and the ratio to
ideal. Never report a single run or the minimum. If a helper errored or a run was partial, say so. Don't
present partial output as a result.
