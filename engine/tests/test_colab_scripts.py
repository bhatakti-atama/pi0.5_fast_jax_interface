from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "colab" / "run_e2_tpu.sh"


def test_e2_script_clears_compile_cache_before_first_benchmark():
    # A re-run on a surviving VM must not record a warm cache under the "cold" label.
    text = SCRIPT.read_text()
    assert 'rm -rf "$CACHE"' in text
    assert text.index('rm -rf "$CACHE"') < text.index("--label e2 ")
