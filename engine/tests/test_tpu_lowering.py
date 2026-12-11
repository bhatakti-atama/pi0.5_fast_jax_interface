import pytest

from tools.precheck_tpu import lower_config


@pytest.mark.parametrize("name", ["pi05_libero", "pi05_droid"])
def test_lowers_for_tpu(name):
    # Shapes only (no weights): compiles the real model's program for a TPU target on the CPU.
    text = lower_config(name, num_steps=10)
    assert "while" in text


def test_lowers_e3_bucket_for_tpu():
    # E3 runs the prompt at a bucket length; the real config must lower at that shape too.
    text = lower_config("pi05_libero", num_steps=10, variant="e3", tokens=32)
    assert "while" in text and "1x32x" in text.replace("tensor<", "")


def test_lowers_e9_for_tpu():
    # E9 passes the adaRMS table in as an argument (ShapeDtypeStructs here, like the params).
    text = lower_config("pi05_libero", num_steps=10, variant="e9", tokens=32)
    assert "while" in text
