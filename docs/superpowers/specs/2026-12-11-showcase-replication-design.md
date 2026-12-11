# Showcase and replication: design

**Date:** 2026-12-11. **Status:** proposed, waiting for the user's approval.

## Intent

The user will share a post about this project. Two kinds of people will come to the repo from it:

1. **Readers** who want to see what was achieved: on a TPU v5e, π0.5 went from 52.7 ms (stock openpi) to
   26.8 ms (1.97×), with the same answers as openpi. They also want to know what's left.
2. **Users** who want to run it: reproduce the numbers themselves, or call the engine from their own code.

Success: a reader gets the headline, a chart and "what's left" from the first screen of the README. A user
goes from a fresh clone to their own version of the results table with one Colab notebook and no files
from the user's Drive.

## Goals

- A README that works as a landing page: headline, chart, results table, what's left, quickstart, links.
- Replication from GitHub alone: one Colab notebook that clones the repo, runs the E0 → E2 → E3 → E9 sweep
  with parity checks, and prints a table to compare with the README.
- Parity checkable without installing openpi: commit openpi's recorded answers (the `cpu/` and `tpu/`
  fixture sets, ~38 MB for both configs).
- A short, working "use it in your code" example on the existing public API.
- A license, attribution for the LIBERO frames, and a citation entry.
- A CPU test run on every push (GitHub Actions), so the repo shows its tests pass.

## Non-goals

- Packaging for `pip install` or a PyPI release (approach B, not chosen).
- Any change to the engine's math, options or defaults. No new optimization.
- Re-running the openpi baseline in the new notebook. The 52.7 ms baseline stays a recorded Phase 1 result,
  and its 1–1.5 h replication stays in the existing runbook.

## Anti-goals (a failure even if it works)

- A number in the README that isn't in a committed result file, or that differs from it.
- Hiding the history: the phase-by-phase log, the misses (E3's 30.5 ms), and the corrections stay available.
- A notebook that only works with the user's Drive, machine or credentials.
- Overclaiming: the gain is measured on a TPU v5e-1 at batch size 1, and part of the E0 gap is the newer
  compiler, not this project's code. The README says so.

## Constraints

- Results are only comparable on the same TPU type (v5e-1). Other TPU types still run the notebook; their
  numbers are compared only within their own sweep (benchmark rule 7).
- Colab doesn't promise a v5e-1 on its free tier, and getting one may need a paid plan. The README says
  which runtime was used and that availability varies.
- Model weights are never redistributed. The engine downloads openpi's checkpoints from openpi's public
  bucket, under openpi's Apache-2.0 and Gemma's terms.
- The LIBERO frames inside the fixtures are CC-BY 4.0 (Hugging Face `physical-intelligence/libero`):
  redistribution is allowed with attribution (LIBERO paper, arXiv 2306.03310).
- Publishing (push, release tag) is the user's action to approve, after the work is done.

## Approaches

- **A. Landing-page README + one-command Colab notebook (chosen by the user).** The README is rewritten for
  readers. The current README content moves to `docs/project-log.md`. The fixtures needed for parity are
  committed, and one notebook reproduces the sweep from a GitHub clone.
- B. A, plus packaging the engine as an installable library with a versioned release. Better for robot
  users who'd depend on it, but the engine is tied to openpi's checkpoint layout. Deferred.
- C. Minimal: refresh the README, add a license, push. Fast, but replication still needs the user's Drive.

## Design

**README.md** (landing page, in this order):
1. One-line pitch and the headline: `52.7 → 26.8 ms p50 on a TPU v5e (1.97×), same answers as openpi`.
2. Chart: latency per step (openpi, E0, E2, E3, E9) with the target and the ideal, generated from the
   result files.
3. Results table: each step, libero and droid p50/p99, change, parity (% of noise floor). Every number
   comes from `results/`.
4. "How": one line per step, with what it removed and why it's lossless.
5. "What's left": lossless (~1–3 ms on the device in practice, ~3 ms on the host) and lossy (quantization,
   fewer steps; estimates, deferred). Taken from phase3-results.md § E9.
6. Reproduce: an "Open in Colab" badge for the notebook, expected time and TPU type, plus the CPU-only
   commands.
7. Use it: about 10 lines with `Pi05Engine.load`, `warmup`, `infer`.
8. Docs map (primer, study notes, results, project log), license, citation, acknowledgements.

**`docs/project-log.md`:** the current README's phase status and tables, and the Phase 1–3 setup
sections. Linked from the README.

**Chart:** `engine/tools/make_charts.py` reads the committed result JSONs and writes
`docs/assets/latency.svg` (SVG renders on GitHub and diffs as text). matplotlib goes in an optional
dependency group, so the engine's runtime environment doesn't change.

**Fixtures:** un-ignore `results/fixtures/<config>/cpu/` and `.../tpu/` for both configs (~38 MB) and
commit them, with a `results/fixtures/README.md` saying what they are, how they were made
(`reference/make_fixtures.py`) and the LIBERO attribution. The rest (`activations/`, `model_inputs/`,
GPU sets) stays ignored.

**Notebook `colab/reproduce.ipynb`:**
1. Check the TPU type.
2. Clone the repo at a pinned tag.
3. Install the engine (the existing `setup_engine_tpu.sh` logic).
4. Run `bench.sweep --variants e0 e2 e3 e9 e0` with parity against the committed TPU fixtures, libero by
   default. droid is optional.
5. Print a table next to the README's numbers.

The checkpoints download anonymously on first use (~12 GB per config).

**Use-it example:** `examples/run_engine.py`, a runnable version of the README snippet. It uses a fixture's
observation, so it works without a robot. Its text appears in the README.

**CI:** `.github/workflows/tests.yml` runs `uv run pytest -m "not checkpoint"` in `engine/` on CPU on every
push (~75 s), plus `tools.precheck_tpu` (TPU cross-lowering from shapes, no TPU or weights needed). It adds
a badge to the README.

**License and citation:** `LICENSE` (Apache-2.0, matching openpi; the user may pick another) and
`CITATION.cff`. A "Licenses and data" section in the README covers the weights' terms and the LIBERO
attribution.

**Engine change:** none, unless the example shows a gap in the public API. If one does, the fix goes
through tests like any engine change and is listed in the plan.

## Left to the builder

- Exact README wording, chart styling and table layout, within the order above.
- Whether the sweep needs a flag to print a README-style summary, or the notebook formats the result JSON
  itself.
- The pinned tag name (e.g. `v0.1-e9`).
- Confirming that the sweep with 5 variants fits in a Colab session's time. Otherwise, libero only by default.

## Open for the user

- **License:** Apache-2.0 proposed (it matches openpi). MIT also works; it's the user's choice.
- **Publishing:** pushing the 13+ local commits and the tag to GitHub happens only after the user approves
  it at the end.
