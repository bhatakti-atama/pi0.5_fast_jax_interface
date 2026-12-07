import pytest

from tools.precheck_tpu import lower_config


@pytest.mark.parametrize("name", ["pi05_libero", "pi05_droid"])
def test_lowers_for_tpu(name):
    # Shapes only (no weights): compiles the real model's program for a TPU target on the CPU.
    text = lower_config(name, num_steps=10)
    assert "while" in text
