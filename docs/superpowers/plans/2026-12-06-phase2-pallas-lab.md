# Phase 2 — Pallas Toy Lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** complete (2026-12-07), on the RTX 3080 and a Colab TPU v5e-1. 64 tests: the default CPU-only run passes 49 and skips the 15 that need a GPU or TPU; the GPU tests passed on the 3080 and the real-TPU tests on the v5e. Results: [docs/phase2-lab.md](../../phase2-lab.md). Where execution differed from this plan: [As-built notes](#as-built-notes). **Scope (user decision, 2026-12-06):** Labs 1 and 2 only. Lab 3 (quantized matmul) is deferred: the focus now is the memory bottleneck itself; quantization comes back later as its own plan.

**Goal:** Write, test, benchmark and explain two Pallas kernels (a memory-bound tiled elementwise op and a tiled matmul on π0.5's compute-bound prefix and memory-bound suffix shapes) on the RTX 3080 (Triton backend) and a Colab TPU v5e (Mosaic backend), so the Phase 3 engine kernels are built on understood ground.

**Architecture:** A new `lab/` folder with its own `uv` environment on current JAX (0.12.1), separate from openpi's 0.5.3 env. Shared helpers live in `lab/common/` (roofline math, error checks, a benchmark wrapper over Phase 1's `reference/benchlib.py`). Each lab is a folder with a plain-`jnp` reference, the kernel(s), tests, a benchmark script and a `NOTES.md`. TPU kernels are tested locally in Pallas interpret mode and measured on Colab; GPU kernels run on the 3080 directly.

**Tech Stack:** Python ≥3.11, uv, JAX 0.12.1 (`jax[cuda12]` locally, `jax[tpu]` on Colab), `jax.experimental.pallas` (+ `.triton` on GPU, `.tpu` on TPU), pytest.

**Spec:** [docs/superpowers/specs/2026-12-04-pi05-tpu-inference-engine-design.md](../specs/2026-12-04-pi05-tpu-inference-engine-design.md), §7 "Phase 2", plus §6 (benchmark protocol). Project skills that apply to every task: `pallas-kernel`, `benchmark`, `study-notes`, `colab-tpu` (Task 6).

**Working style (user decision, spec §8):** Claude writes all code; the user studies it. Lab kernels are **heavily commented for study** (spec §8): every grid, `BlockSpec` index map and tile choice explains *why*. Every task ends with a **Study** note.

## Global Constraints

- Lab env: `lab/pyproject.toml`, JAX pinned `==0.12.1` (verified 2026-12-06 on the 3080: Triton lowering and TPU interpret mode both work). Never touch openpi's env.
- API names verified on 0.12.1: `jax.experimental.pallas` (`pl.pallas_call`, `pl.BlockSpec`, `pl.ds`, `pl.when`, `pl.program_id`, `pl.num_programs`, `pl.CostEstimate`); `jax.experimental.pallas.tpu as pltpu` (`pltpu.VMEM`, `pltpu.CompilerParams(dimension_semantics=...)`, `pltpu.InterpretParams`); `jax.experimental.pallas.triton as pltriton` (`pltriton.CompilerParams(num_warps=, num_stages=)`).
- Interpret mode: TPU kernels use `interpret=pltpu.InterpretParams()` (simulates VMEM scratch and TPU semantics on CPU/GPU); GPU kernels use `interpret=True`.
- Every GPU run sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` (set in `lab/conftest.py` and at the top of each bench script, before `import jax`).
- Benchmarks (spec §6, `benchmark` skill): first call timed separately as `first_call_ms`; then 5 warmup calls discarded; **≥50 timed calls (we use 100)**, each ending in `jax.block_until_ready`; report p50/p90/p99/max/mean in ms; fixed inputs from `jax.random.key(0)`, already on device (*device* view). Timing goes through `reference/benchlib.time_calls`. Don't write a second timing loop.
- Results: `results/phase2/<device-slug>-<kernel>-<label>.json` via `benchlib.result_path("phase2", ...)` and `benchlib.write_result`. Metadata = `benchlib.collect_metadata(kernel, label)` plus `shapes`, `dtypes`, `block_sizes`, `reps`. Kernel names: `lab1-gelu`, `lab2-matmul`. Traces go in `results/phase2/traces/` (git-ignored).
- Peaks for roofline (primer §2.4): RTX 3080 59e12 FLOP/s bf16, 760e9 B/s; TPU v5e (`"TPU v5 lite"`) 197e12, 819e9; TPU v6e (`"TPU v6 lite"`) 918e12, 1640e9.
- Correctness: kernels output bf16 and accumulate in f32. The oracle is the reference computed in **float32**, then compared to the kernel output with `common.check.assert_close` (rtol 2⁻⁷, atol 2⁻⁸ × max|ref|). Report max-abs and mean-abs error, not just pass/fail.
- Real π0.5 shapes (spec): Lab 2 prefix MLP `(968×2048)@(2048×16384)`, suffix MLP `(16×1024)@(1024×4096)`.
- **Small kernels are timed amortized.** A µs-scale kernel timed one call at a time measures Python dispatch, not the kernel. For the Lab 2 suffix shape, the timed function is one `jit` that applies the op to `reps = 16` **distinct** weight arrays (a Python list, unrolled; total weights > the 3080's 5 MB L2) and returns the sum of outputs; per-op time = time ÷ reps. The XLA baselines are timed the same way. Lab 1 and the Lab 2 prefix shape use `reps = 1`.
- Kernel-file split (`pallas-kernel` skill): Triton code in `*_gpu.py`, Mosaic code in `*_tpu.py`. Lab 1's kernel uses only portable features, so it is one file.

## Review Focus

1. **Shapes that don't divide the block.** M = 968 (and the 10–50 action rows Phase 3 will see) are not multiples of any sane block. Expect correct output for these real shapes → kernels pad M up with `common.pad.pad_rows` and slice the result; K/N must divide and raise `ValueError` naming the shape and block otherwise (tests in Tasks 2, 4).
2. **Benchmark on an unknown device** (e.g. Colab hands out a v6e or v4). Expect timings saved with `pct_*` fields `null`, not a crash → `peak_for` returns `None`; test in Task 1.
3. **A sweep config that fails to compile** (block too big for Triton or VMEM). Expect it recorded as `{"status": "failed", "error": ...}` and the sweep continuing → test in Task 1.
4. **Odd M on the suffix shape.** π0.5 sends 10 (LIBERO) or 15 (DROID) action tokens, not 16. Expect `matmul_*` to be correct at M = 10 and 15 → add `(10, 1024, 4096)` and `(15, 1024, 4096)` to the interpret tests in Task 4.
5. **Output layout mismatch between kernel and reference.** A swapped index map can produce a correctly shaped but transposed/shuffled result that still has the right magnitude → tests use non-symmetric random inputs (never all-ones alone), so `assert_close` catches it (Tasks 2, 4).

---

### Task 1: Lab environment and shared helpers

**Files:**
- Create: `lab/pyproject.toml`, `lab/pytest.ini`, `lab/conftest.py`, `lab/common/__init__.py`, `lab/common/roofline.py`, `lab/common/check.py`, `lab/common/pad.py`, `lab/common/kbench.py`
- Test: `lab/tests/test_env.py`, `lab/tests/test_common.py`
- Modify: `.gitignore` (add `results/phase2/traces/`, `lab/.venv/`), `README.md` (lab setup lines)

**Interfaces:**
- Produces:
  - `roofline.Peak(flops: float, bytes_per_s: float)`; `roofline.peak_for(device_kind: str) -> Peak | None`
  - `roofline.Cost(flops: float, bytes: float)` with `.intensity` (flops/bytes) and `.ideal_ms(peak) -> float` = max(flops/peak.flops, bytes/peak.bytes_per_s)×1e3
  - `roofline.elementwise_cost(n: int, in_bytes: int, out_bytes: int, flops_per_elem: float) -> Cost`
  - `roofline.matmul_cost(m, k, n, *, x_bytes=2, w_bits=16, out_bytes=2, scale_bytes=0) -> Cost`: flops = 2mkn; bytes = m·k·x_bytes + k·n·w_bits/8 + m·n·out_bytes + scale_bytes
  - `roofline.achieved(cost: Cost, ms: float, peak: Peak | None) -> dict` with keys `gb_per_s`, `tflop_per_s`, `ideal_ms`, `measured_over_ideal`, `pct_peak_bw`, `pct_peak_flops` (the last four `None` when `peak is None`)
  - `check.error_stats(out, ref) -> {"max_abs", "mean_abs", "ref_max_abs"}` (floats, computed in float32 numpy)
  - `check.assert_close(out, ref, *, rtol=2**-7, atol_frac=2**-8) -> dict`: passes when `|out−ref| ≤ rtol·|ref| + atol_frac·max|ref|` elementwise; returns `error_stats`; the `AssertionError` message includes the stats and the worst index
  - `pad.pad_rows(x, multiple: int) -> tuple[Array, int]`: zero-pads axis 0 up to a multiple, returns `(padded, original_rows)`
  - `kbench.bench(fn: Callable[[], Any], *, iters=100, reps=1) -> dict`: `first_call_ms` (one blocked call), then `benchlib.time_calls(fn, warmup=5, iters=iters)`; returns `summarize_ms` of the samples **divided by `reps`**, plus `first_call_ms`, `reps`
  - `kbench.sweep(configs: list[dict], make_fn: Callable[[dict], Callable[[], Any]], *, iters=100, reps=1) -> list[dict]`: each entry `{"config": c, "status": "ok", "timing": bench(...)}` or `{"config": c, "status": "failed", "error": "<ExcType>: <first line>"}`
  - `kbench.save(kernel: str, label: str, results: dict, extra_meta: dict) -> Path`
  - `kbench` imports Phase 1's `benchlib` by inserting `<project root>/reference` into `sys.path` (computed from `__file__`), so bench scripts work when run with `python -m` from `lab/`, not only under pytest
  - pytest markers `gpu` (skipped unless `jax.default_backend() == "gpu"`) and `tpu` (skipped unless `"tpu"`), applied in `lab/conftest.py`. `pythonpath = . ../reference` so tests import `common.*`, `lab1_elementwise.*` and `benchlib`.

- [x] **Step 1: Write `lab/pyproject.toml` and install**

Project `pi05-lab`, `requires-python = ">=3.11"`, deps `jax==0.12.1`, `numpy`, `pytest`; optional extras `cuda12 = ["jax[cuda12]==0.12.1"]`, `tpu = ["jax[tpu]==0.12.1"]`. No package build (`[tool.uv] package = false`).
Run: `uv sync --project lab --extra cuda12`
Expected: completes; `lab/uv.lock` created (commit it).

- [x] **Step 2: Write `lab/tests/test_env.py`**

`test_jax_version` asserts `jax.__version__ == "0.12.1"`. `test_gpu_pallas_smoke` (marked `gpu`) runs a 1-block Pallas copy kernel and asserts output equals input. `test_tpu_interpret_smoke` runs a 2-step reduction kernel with a `pltpu.VMEM` scratch under `pltpu.InterpretParams()` and asserts the sum.
Run: `uv run --project lab pytest lab/tests/test_env.py -v`
Expected: 3 passed.

- [x] **Step 3: Write failing tests in `lab/tests/test_common.py`**

```python
def test_peak_for_known_and_unknown():
    assert peak_for("TPU v5 lite") == Peak(197e12, 819e9)
    assert peak_for("TPU v4") is None

def test_matmul_cost_bytes_and_intensity():
    c = matmul_cost(16, 1024, 4096)
    assert c.flops == 2 * 16 * 1024 * 4096
    assert c.bytes == 16*1024*2 + 1024*4096*2 + 16*4096*2
    assert matmul_cost(16, 1024, 4096, w_bits=4).bytes == 16*1024*2 + 1024*4096//2 + 16*4096*2

def test_ideal_ms_takes_the_slower_roof():
    p = Peak(flops=1e12, bytes_per_s=1e9)
    assert Cost(flops=1e9, bytes=1e9).ideal_ms(p) == pytest.approx(1000.0)   # memory-bound
    assert Cost(flops=1e13, bytes=1.0).ideal_ms(p) == pytest.approx(10000.0) # compute-bound

def test_achieved_without_peak_has_null_percentages():
    a = achieved(Cost(1e9, 1e9), 1.0, None)
    assert a["gb_per_s"] == pytest.approx(1000.0) and a["pct_peak_bw"] is None

def test_assert_close_passes_rounding_and_catches_wrong_tile():
    ref = np.linspace(-4, 4, 4096, dtype=np.float32)
    assert_close(ref.astype(jnp.bfloat16), ref)           # bf16 rounding only
    bad = ref.copy(); bad[1024:2048] = 0
    with pytest.raises(AssertionError, match="max_abs"): assert_close(bad, ref)

def test_pad_rows():
    p, m = pad_rows(jnp.ones((10, 4)), 16)
    assert p.shape == (16, 4) and m == 10 and float(p[10:].sum()) == 0
    assert pad_rows(jnp.ones((16, 4)), 16)[0].shape == (16, 4)

def test_bench_divides_by_reps_and_excludes_first_call(): ...
    # fn sleeps 0.2 s on its first call and 1 ms after; bench(fn, iters=10, reps=2)
    # asserts first_call_ms >= 200, p50 within [0.4, 2.0] ms, n == 10, reps == 2

def test_sweep_records_failures_and_continues():
    def make(c):
        if c["b"] == 2: raise ValueError("block too big\nmore")
        return lambda: jnp.zeros(())
    out = sweep([{"b": 1}, {"b": 2}, {"b": 3}], make, iters=3)
    assert [r["status"] for r in out] == ["ok", "failed", "ok"]
    assert out[1]["error"] == "ValueError: block too big"
```
(Also make the failure a compile-time one: an exception raised on the first *call*, not only in `make`, must be caught the same way.)

- [x] **Step 4: Run to see them fail**

Run: `uv run --project lab pytest lab/tests/test_common.py -v`
Expected: FAIL with `ModuleNotFoundError: common.roofline`.

- [x] **Step 5: Implement `common/roofline.py`, `check.py`, `pad.py`, `kbench.py`** to the Interfaces above. `kbench.save` merges `extra_meta` into `collect_metadata(kernel, label)` and writes with `result_path("phase2", device_kind, kernel, label)`.

- [x] **Step 6: Run all lab tests**

Run: `uv run --project lab pytest lab -v`
Expected: all pass (11).

- [x] **Step 7: Commit**

```bash
git add lab/ .gitignore README.md
git commit -m "feat(lab): Phase 2 lab env on JAX 0.12.1 and shared roofline/check/bench helpers"
```

**Study:** `lab/common/roofline.py` against primer §2.2 (intensity, ridge point) and §2.4 (peaks). Work out by hand: the intensity of the suffix MLP matmul and the prefix MLP matmul in bf16, and which side of the v5e ridge (~240) each lands on. `kbench.bench`: why `first_call_ms` is separate (compilation, primer §3.2), and why tiny kernels are timed with `reps` (dispatch overhead, primer §2.3 "fixed overheads").

---

### Task 2: Lab 1 — tiled elementwise kernel

**Files:**
- Create: `lab/lab1_elementwise/__init__.py`, `lab/lab1_elementwise/ref.py`, `lab/lab1_elementwise/kernel.py`
- Test: `lab/tests/test_lab1.py`

**Interfaces:**
- Consumes: `common.check.assert_close`
- Produces:
  - `ref.gelu_affine_ref(x, scale, bias, *, dtype=None) -> Array`: `gelu(x·scale + bias)` with `jax.nn.gelu(approximate=True)`, computed in float32, cast to `dtype or x.dtype`
  - `kernel.gelu_affine(x, scale, bias, *, block=(256, 1024), interpret=False) -> Array`: `x` is `(R, C)` bf16; `scale` and `bias` are `(1, C)` bf16 (per-column, like a layer's affine). 2-D grid `(R//br, C//bc)`; `x`/out `BlockSpec((br, bc), lambda i, j: (i, j))`; `scale`/`bias` `BlockSpec((1, bc), lambda i, j: (0, j))`. Body upcasts to f32, computes, casts back. Raises `ValueError` if `R % br` or `C % bc`. Passes `cost_estimate=pl.CostEstimate(flops=…, bytes_accessed=4·R·C + 4·C, transcendentals=R·C)`.
  - `kernel.LAB1_SHAPE = (8192, 8192)` (64M elements, 128 MiB in bf16)

- [x] **Step 1: Write the failing tests**

```python
SHAPES_BLOCKS = [((256, 256), (64, 128)), ((1024, 4096), (256, 1024)), ((512, 2048), (16, 2048))]

@pytest.mark.parametrize("shape,block", SHAPES_BLOCKS)
def test_matches_reference_interpret(shape, block):
    x, s, b = make_inputs(shape, seed=0)          # normal(0, 2) bf16; s, b (1, C)
    out = gelu_affine(x, s, b, block=block, interpret=True)
    stats = assert_close(out, gelu_affine_ref(x, s, b, dtype=jnp.float32))
    assert out.dtype == jnp.bfloat16 and out.shape == shape

@pytest.mark.gpu
@pytest.mark.parametrize("shape,block", SHAPES_BLOCKS + [(LAB1_SHAPE, (256, 1024))])
def test_matches_reference_gpu(shape, block): ...   # same, compiled

def test_scale_and_bias_are_per_column():
    # x = ones, scale = arange(C), bias = 0 → column j must equal gelu(j); catches a wrong index map
    ...

def test_rejects_non_dividing_block():
    with pytest.raises(ValueError, match=r"\(1000, 1024\).*\(256, 1024\)"):
        gelu_affine(*make_inputs((1000, 1024), 0), block=(256, 1024), interpret=True)
```

- [x] **Step 2: Run to see them fail**

Run: `uv run --project lab pytest lab/tests/test_lab1.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [x] **Step 3: Implement `ref.py` and `kernel.py`** per Interfaces. Comment the grid, both index maps (why `scale`'s row index is always 0), and the f32 upcast (bf16 has 8 bits of precision; doing gelu's polynomial in bf16 would add error, primer §3.4 table).

- [x] **Step 4: Run the tests**

Run: `uv run --project lab pytest lab/tests/test_lab1.py -v`
Expected: all pass on the 3080 (interpret + gpu).

- [x] **Step 5: Commit**

```bash
git add lab/lab1_elementwise lab/tests/test_lab1.py
git commit -m "feat(lab1): tiled fused gelu(x*scale+bias) Pallas kernel"
```

**Study:** `kernel.py` top to bottom. Draw the grid for `(1024, 4096)` with block `(256, 1024)`: how many programs, and which tile of `x` and `scale` program `(2, 3)` sees (primer §3.3). Be able to say why this kernel is memory-bound (FLOPs per byte ≈ 10/4, far below any ridge point).

---

### Task 3: Lab 1 — benchmark, block sweep, notes (3080)

**Files:**
- Create: `lab/lab1_elementwise/bench.py`, `lab/lab1_elementwise/NOTES.md`
- Output: `results/phase2/nvidia-geforce-rtx-3080-lab1-gelu-sweep.json`

**Interfaces:**
- Consumes: `gelu_affine`, `gelu_affine_ref`, `LAB1_SHAPE`, `kbench.bench/sweep/save`, `roofline.elementwise_cost/achieved/peak_for`
- Produces: CLI `uv run --project lab python -m lab1_elementwise.bench [--label sweep] [--quick]` (run from `lab/`), backend picked from `jax.default_backend()`. Results dict: `{"xla": {timing, achieved}, "sweep": [ {config, status, timing, achieved} ... ], "best": {...}}`. `--quick` = 3 configs, 10 iters (for Colab smoke).

- [x] **Step 1: Write `bench.py`.** Sweep one axis at a time: `br ∈ {8, 16, 32, 64, 128, 256, 512, 1024}` with `bc = 1024`, then `bc ∈ {128, 256, 512, 1024, 2048, 4096, 8192}` at the best `br`. On TPU skip `br < 16` (bf16 packs 16 rows per vreg tile; `pallas-kernel` skill), recorded as `"skipped"`. Each entry gets `achieved(elementwise_cost(R·C, 2, 2, flops_per_elem=10), p50, peak)`. Print a table: block, p50, p99, GB/s, % peak BW. XLA baseline = `jax.jit(gelu_affine_ref)`.

- [x] **Step 2: Run on the 3080**

Run: `nvidia-smi` (nothing else on the GPU), then `cd lab && uv run python -m lab1_elementwise.bench --label sweep`
Expected: table printed; JSON written; best kernel ≥ 532 GB/s (70% of 760). If below, the notes explain from the sweep why, and the plan's DoD box stays unticked.

- [x] **Step 3: Write `NOTES.md` (3080 section)**: roofline numbers, the two sweep tables, why too-small blocks are slow (per-program overhead, too little data in flight to hide HBM latency) and too-large blocks are slow or fail (registers/shared memory per Triton program, fewer programs than SMs × occupancy), XLA's GB/s next to ours. Leave a `## TPU v5e` heading with "pending Task 6".

- [x] **Step 4: Commit**

```bash
git add lab/lab1_elementwise results/phase2/*lab1-gelu-sweep.json
git commit -m "feat(lab1): benchmark + block sweep on RTX 3080, notes"
```

**Study:** the sweep table in `NOTES.md`. Explain the shape of the GB/s-vs-block curve in your own words. Compare our GB/s to XLA's: if XLA matches us, why (XLA already fuses elementwise chains, primer §3.2)?

---

### Task 4: Lab 2 — tiled matmul kernels (GPU and TPU)

**Files:**
- Create: `lab/lab2_matmul/__init__.py`, `lab/lab2_matmul/ref.py`, `lab/lab2_matmul/shapes.py`, `lab/lab2_matmul/matmul_gpu.py`, `lab/lab2_matmul/matmul_tpu.py`
- Test: `lab/tests/test_lab2.py`

**Interfaces:**
- Consumes: `common.pad.pad_rows`, `common.check.assert_close`
- Produces:
  - `shapes.LAB2_SHAPES = {"prefix_mlp": (968, 2048, 16384), "suffix_mlp": (16, 1024, 4096)}` as `(M, K, N)`
  - `ref.matmul_ref(a, b, *, dtype=jnp.bfloat16) -> Array`: f32 dot, cast to `dtype`
  - `matmul_gpu.matmul_gpu(a, b, *, bm=64, bn=128, bk=32, num_warps=4, num_stages=3, interpret=False) -> Array`: Triton style. 2-D grid `(Mp//bm, N//bn)`; `a` block `(bm, K)`, `b` block `(K, bn)`; body loops `K//bk` times with `lax.fori_loop`, slicing `a_ref[:, pl.ds(k*bk, bk)]` and `b_ref[pl.ds(k*bk, bk), :]`, f32 accumulator in the loop carry. Passes `pltriton.CompilerParams(num_warps=, num_stages=)`.
  - `matmul_tpu.matmul_tpu(a, b, *, bm=256, bn=512, bk=512, interpret=False) -> Array`: Mosaic style. 3-D grid `(Mp//bm, N//bn, K//bk)` with K last; `pltpu.VMEM((bm, bn), jnp.float32)` scratch zeroed at `k == 0`, written out at `k == last`; `pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary"))`. `interpret=True` maps to `pltpu.InterpretParams()`.
  - Both: `a (M, K)`, `b (K, N)` bf16; M padded with `pad_rows(a, bm)` and sliced back; `ValueError` if `K % bk` or `N % bn`; `bm` clipped to `Mp` when M is small (so suffix M=16 runs with `bm=16`); `cost_estimate` set.

- [x] **Step 1: Write the failing tests**

```python
SMALL = [(64, 256, 256), (16, 512, 1024), (100, 256, 512), (10, 1024, 4096), (15, 1024, 4096)]   # 100/10/15 exercise padding

@pytest.mark.parametrize("mkn", SMALL)
def test_tpu_kernel_interpret(mkn):
    a, b = make_ab(mkn, seed=0)
    out = matmul_tpu(a, b, bm=16, bn=128, bk=128, interpret=True)
    assert out.shape == (mkn[0], mkn[2])
    assert_close(out, matmul_ref(a, b, dtype=jnp.float32))

@pytest.mark.parametrize("mkn", SMALL)
def test_gpu_kernel_interpret(mkn): ...   # matmul_gpu(..., bm=16, bn=64, bk=32, interpret=True)

@pytest.mark.gpu
@pytest.mark.parametrize("name", ["prefix_mlp", "suffix_mlp"])
def test_gpu_kernel_real_shapes(name): ...   # default blocks, compiled

@pytest.mark.tpu
@pytest.mark.parametrize("name", ["prefix_mlp", "suffix_mlp"])
def test_tpu_kernel_real_shapes(name): ...   # default blocks, compiled on Colab

def test_reduction_axis_accumulates_not_overwrites():
    # a = ones (16, 512), b = ones (512, 128), bk=128 → every output == 512 (not 128)
    ...

def test_rejects_non_dividing_k():
    with pytest.raises(ValueError, match="K"): matmul_tpu(*make_ab((16, 300, 128), 0), bk=128, interpret=True)
```

- [x] **Step 2: Run to see them fail**

Run: `uv run --project lab pytest lab/tests/test_lab2.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [x] **Step 3: Implement `ref.py`, `shapes.py`, `matmul_gpu.py`, `matmul_tpu.py`.** Comment both files side by side: why Triton loops over K *inside* one program (Triton gives no guarantee that grid steps run in order, so an accumulator can't live across them), and why Mosaic puts K on the grid (`"arbitrary"` = sequential, so the VMEM accumulator persists; Pallas double-buffers the next K tile while this one multiplies, which is the pipelining in the Pallas TPU docs).

- [x] **Step 4: Run the tests**

Run: `uv run --project lab pytest lab/tests/test_lab2.py -v`
Expected: all pass on the 3080; `tpu` tests skipped.

- [x] **Step 5: Commit**

```bash
git add lab/lab2_matmul lab/tests/test_lab2.py
git commit -m "feat(lab2): tiled matmul, Triton (in-kernel K loop) and Mosaic (K grid + VMEM accumulator)"
```

**Study:** `matmul_tpu.py` first, then `matmul_gpu.py`. Trace the three grid axes for the suffix shape with default blocks. Answer: what would go wrong if K's dimension semantics were `"parallel"`? Why is the accumulator f32 when inputs and output are bf16 (primer §3.4)?

---

### Task 5: Lab 2 — benchmark, block sweep, notes (3080)

**Files:**
- Create: `lab/lab2_matmul/bench.py`, `lab/lab2_matmul/NOTES.md`
- Output: `results/phase2/nvidia-geforce-rtx-3080-lab2-matmul-sweep.json`

**Interfaces:**
- Consumes: Task 4 kernels, `LAB2_SHAPES`, Task 1 helpers
- Produces: CLI `python -m lab2_matmul.bench [--label sweep] [--quick]` (run from `lab/`); kernel chosen by backend (`gpu` → `matmul_gpu`, `tpu` → `matmul_tpu`). Results: per shape `{"xla": …, "sweep": [...], "best": …, "pct_of_xla": 100 · xla_p50 / best_p50}` (100 = as fast as XLA).

- [x] **Step 1: Write `bench.py`.** Per shape: XLA baseline `jax.jit(lambda a, b: jnp.dot(a, b, preferred_element_type=jnp.float32).astype(jnp.bfloat16))`. `reps = 1` for `prefix_mlp`, `reps = 16` for `suffix_mlp` (Global Constraints). Sweeps, one axis at a time from the defaults: GPU `bm ∈ {16, 32, 64, 128}`, `bn ∈ {32, 64, 128, 256}`, `bk ∈ {32, 64, 128}`, `num_warps ∈ {4, 8}`; TPU `bm ∈ {128, 256, 512}` (suffix: `{16}`), `bn ∈ {128, 256, 512, 1024}`, `bk ∈ {256, 512, 1024, 2048}`. `achieved(matmul_cost(M, K, N), p50, peak)` using **real M**, not padded (padding is waste we pay for).

- [x] **Step 2: Run on the 3080**

Run: `cd lab && uv run python -m lab2_matmul.bench --label sweep`
Expected: table per shape; JSON written. No gate; record % of `jnp.dot` and % of roofline.

- [x] **Step 3: Write `NOTES.md` (3080 section)**: intensity of each shape (prefix ≈ 900+ FLOPs/byte → compute-bound; suffix ≈ 16 → memory-bound), measured TFLOP/s or GB/s vs. peak, our kernel vs. `jnp.dot` (cuBLAS/Triton autotuned) and why, padding cost of 968 → `bm` multiple. `## TPU v5e` heading "pending Task 6".

- [x] **Step 4: Commit**

```bash
git add lab/lab2_matmul results/phase2/*lab2-matmul-sweep.json
git commit -m "feat(lab2): matmul benchmark + sweep on RTX 3080, notes"
```

**Study:** `NOTES.md`. Use primer §2.2's formula to predict the suffix time from bytes alone, then compare with the measurement. Why does the best tile for the prefix differ from the best tile for the suffix?

---

### Task 6: Colab TPU — setup script, runner, runbook

**Files:**
- Create: `lab/colab/setup_lab_tpu.sh`, `lab/colab/run_lab_tpu.sh`
- Modify: `docs/colab-tpu-runbook.md` (add a "Phase 2 lab" part; rename title to cover both phases), `reference/colab/pack.sh` only if `lab/` is missing from the archive (it's committed, so `git archive HEAD` should include it; verify)

**Interfaces:**
- Consumes: all lab CLIs and tests
- Produces:
  - `bash lab/colab/setup_lab_tpu.sh`: idempotent. Installs uv if missing, creates `lab/.venv` with `uv venv --python 3.12` if missing, installs `"jax[tpu]==0.12.1" numpy pytest` with `uv pip install --python lab/.venv/bin/python`, prints `jax.devices()`. Expected last line: `JAX 0.12.1 devices: [TpuDevice(...)]`.
  - `bash lab/colab/run_lab_tpu.sh <drive_results_dir>`: runs `pytest lab -v` (real-device `tpu` tests included), then the two bench scripts with `--label sweep`, copying `results/phase2/` to the Drive folder **after each step** (sessions disconnect). Uses `lab/.venv/bin/python` directly, never `uv run` (avoids re-syncing CUDA JAX from the lockfile).

- [x] **Step 1: Write both scripts.** `set -euo pipefail`; `JAX_PLATFORMS=tpu`; each step prints `== n/3 <name>`.

- [x] **Step 2: Local dry check.** `bash -n` on both scripts; `bash reference/colab/pack.sh && tar -tzf pi05-engine.tar.gz | grep -c '^lab/'` → nonzero. Also run each bench with `--quick` locally to catch CLI errors.

- [x] **Step 3: Write the runbook part.** Cells: (1) which TPU; (2) Drive + unpack tarball; (3) `setup_lab_tpu.sh`; (4) `run_lab_tpu.sh /content/drive/MyDrive/pi05_engine/results`; (5) copy-back command for the desktop. Each with expected output, a ~time estimate, and a "disconnected?" note (re-run cells 2–3, then 4; finished steps are already on Drive). If Colab gives a TPU other than v5e, results still save (unknown-device roofline is `null` for unknown kinds; v6e has peaks).

- [x] **Step 4: Commit**

```bash
git add lab/colab docs/colab-tpu-runbook.md
git commit -m "feat(lab): Colab TPU setup/runner scripts and Phase 2 runbook cells"
```

- [x] **Step 5: User runs the runbook on Colab** and copies `results/phase2/` back. Claude checks each JSON's metadata (device kind, JAX 0.12.1, project commit) before using any number (`colab-tpu` skill).

**Study:** the runbook. Know which TPU-only features (VMEM scratch, `dimension_semantics`) were only simulated until this run, and which tests would fail first if Mosaic rejected a block shape.

---

### Task 7: TPU results, write-up, status updates

**Files:**
- Modify: `lab/lab1_elementwise/NOTES.md`, `lab/lab2_matmul/NOTES.md` (TPU sections), `README.md` (status table + Phase 2 results), spec §7 Phase 2 (status line, DoD ticks), `docs/primer.md` (only where a measurement contradicts an estimate), spec §8 (record the Lab 3 deferral), this plan (status + as-built notes)
- Create: `docs/phase2-lab.md`
- Add: `results/phase2/tpu-v5-lite-*.json`

- [x] **Step 1: Fill each NOTES.md TPU section** from the returned JSON: sweep tables, % of peak, comparison to the 3080, explanations of the curves.

- [x] **Step 2: Write `docs/phase2-lab.md`**: one section per lab (what, DoD result per device, key table, the one lesson), then "what this means for Phase 3" (which ideas carry into E1, the suffix's memory-bound matmuls, and tile sizes to start from), and a note that Lab 3 is deferred.

- [x] **Step 3: Update README status (Phase 2 done, date), spec §7 Phase 2 status, and this plan's status + as-built table.** Then run the whole local suite: `uv run --project lab pytest lab -v` → all pass.

- [x] **Step 4: Commit**

```bash
git add lab results/phase2 docs README.md
git commit -m "docs: Phase 2 Pallas lab results on RTX 3080 and TPU v5e"
```

**Study:** `docs/phase2-lab.md`. Be able to explain, from your own numbers, why the suffix matmul is limited by bytes moved and the prefix by math, and what that means for where Phase 3's speedups must come from.

---

## Definition of done (spec §7 Phase 2)

- [x] Lab 1: passes vs. reference; ≥ 70% of peak bandwidth on the 3080; runs on Colab TPU; block-size sweep table for both; notes explain too-small vs. too-large blocks.
- [x] Lab 2: correct within bf16 tolerance; per shape × device, % of `jnp.dot` and % of roofline; notes explain compute- vs. memory-bound with primer §2.2.
- Lab 3: deferred by the user (2026-12-06); not part of this plan.

## As-built notes

Where execution differed from the plan above, and why. Each change is in the code and covered by tests.

| # | Plan said | What was done | Why |
|---|---|---|---|
| 1 | `requires-python >= 3.11` | `>= 3.12` | JAX 0.12.1 wheels need Python 3.12+ |
| 2 | — | JAX's "Pallas Triton backend is deprecated" warning filtered in `pytest.ini` | Mosaic GPU needs Hopper; Triton is the only Pallas backend on the 3080 |
| 3 | `gelu_affine` default block (256, 1024), unjitted | `jax.jit` wrapper, default (32, 1024) | Un-jitted `pallas_call` recompiled every call (32 s each at (256, 1024)) |
| 4 | — | `MAX_TRITON_BLOCK_ELEMS = 32768`: larger blocks refused on GPU | First added on a wrong diagnosis (a Triton bug); the corruption was faulty VRAM on this 3080 (pattern test + `memtest_vulkan`). Kept because larger blocks only got slower and compile very slowly |
| 5 | Sweeps record compile failures | `kbench.sweep(check=...)`: each config's output is checked before timing; wrong ones are recorded as `"wrong"` | A wrong-but-fast config must never become a result |
| 6 | Lab 1 sweep `br ≥ 8`, `bc ≥ 128` | Also `br ∈ {1, 2, 4}`, `bc ∈ {32, 64}` (skipped on TPU) | The first sweep only showed the too-large side of the curve |
| 7 | Amortized timing: 16 distinct weights | 16 distinct (input, weight) pairs | With a shared input, XLA's dot merger copied all weights into one array and the XLA baseline looked 2.4× slower |
| 8 | `JAX_PLATFORMS=tpu` on Colab | `tpu,cpu` | TPU interpret mode calls back into the CPU |
| 9 | — | Extra Colab probe: read-only vs. read+write bandwidth at two sizes, then saved as `lab/probes/tpu_overhead.py` (three sizes + line fit) | Suggested a ~0.19 ms fixed per-call cost on the TPU and ~700 GB/s for extra bytes; an estimate until the saved probe is run on Colab |
| 10 | Lab 3 (Tasks 6–8 of the original plan) | Deferred | User decision 2026-12-06: memory bottleneck first |
| 11 | `bm` shrinks to M rounded up to 16 | `matmul_gpu` rounds to the next power of two ≥ 16 | Final review: Triton only accepts power-of-two blocks, so M = 33–48 crashed |
| 12 | Amortized harness for every shape | With one matmul per call (prefix), the timed function returns the plain bf16 matmul | Final review: converting to f32 let XLA fold the convert into its gemm, biasing the prefix comparison against Pallas. The prefix numbers on file predate this fix |
| 13 | 3080 for GPU correctness and timing | 3080 not used; local checks CPU-only (interpret mode + TPU cross-lowering, `tools/precheck_tpu.py`); real-TPU correctness and timing on Colab | The 3080 has faulty VRAM (JAX pattern test + `memtest_vulkan`); user decision 2026-12-07 |
