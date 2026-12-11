from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "colab" / "run_e2_tpu.sh"


def test_e2_script_clears_compile_cache_before_first_benchmark():
    # A re-run on a surviving VM must not record a warm cache under the "cold" label.
    text = SCRIPT.read_text()
    assert 'rm -rf "$CACHE"' in text
    assert text.index('rm -rf "$CACHE"') < text.index("--label e2 ")


SCRIPT_E9 = Path(__file__).resolve().parents[1] / "colab" / "run_e9_tpu.sh"


def test_e9_script_runs_the_e3_e9_sweep_and_traces_e9():
    text = SCRIPT_E9.read_text()
    assert text.index('rm -rf "$CACHE"') < text.index("--label e9 ")  # first E9 benchmark really cold
    assert "--variants e3 e9 e3" in text  # E3 before and after E9, in the same session
    assert "--variant e9 --fixtures" in text and "--label e9-tpu" in text  # E9's own parity
    assert "--label e9-warmcache" in text and "tpu-tests-e9.log" in text
    trace = text[text.index("trace_engine"):]
    assert "--variant e9" in trace and "--label e9-trace-summary" in trace
    assert "e3-" not in text.replace("e3 e9 e3", "")  # no leftover E3 labels or log names


ROOT = Path(__file__).resolve().parents[2]
REPRODUCE = ROOT / "engine" / "colab" / "reproduce.sh"
NOTEBOOK = ROOT / "colab" / "reproduce.ipynb"


def test_reproduce_script_sweeps_all_steps_without_drive():
    text = REPRODUCE.read_text()
    assert "--variants e0 e2 e3 e9 e0" in text and "setup_engine_tpu.sh" in text
    assert "drive" not in text.lower() and "tools.compare_run" in text
    assert "results/fixtures/$config/tpu" in text  # the committed fixtures, not a Drive copy


def test_notebook_clones_pinned_tag_and_runs_script():
    import json

    nb = json.loads(NOTEBOOK.read_text())
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert "--branch v0.1.0" in src and "engine/colab/reproduce.sh" in src and "drive.mount" not in src
    assert "UV_NO_SYNC" in src  # without it uv re-installs the CPU jax and the TPU disappears
