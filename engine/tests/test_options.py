import dataclasses

import pytest

from models.pi05.config import get_config
from models.pi05.options import E0, VARIANTS, EngineOptions, get_options


def test_variants_names_and_values():
    assert list(VARIANTS) == ["e0", "skip_absent", "siglip_batched", "e2", "e3", "e9"]
    off = dict(prompt_buckets=False, precompute_adarms=False)
    assert VARIANTS["e0"] == E0 == EngineOptions(skip_absent_slots=False, siglip_batched=False, **off)
    assert VARIANTS["skip_absent"] == EngineOptions(skip_absent_slots=True, siglip_batched=False, **off)
    assert VARIANTS["siglip_batched"] == EngineOptions(skip_absent_slots=False, siglip_batched=True, **off)
    assert VARIANTS["e2"] == EngineOptions(**off)
    assert VARIANTS["e3"] == EngineOptions(precompute_adarms=False)
    assert VARIANTS["e9"] == EngineOptions()  # the defaults are E9


def test_get_options_unknown_name():
    assert get_options("e9") == EngineOptions()
    with pytest.raises(KeyError, match="e0"):
        get_options("nope")


@pytest.mark.parametrize("slots", [(), (1, 0), (0, 0), (0, 3)])
def test_present_slots_validated(slots):
    with pytest.raises(ValueError, match="present_slots"):
        dataclasses.replace(get_config("tiny"), present_slots=slots)


def test_real_configs_mark_right_wrist_absent():
    for name in ("pi05_libero", "pi05_droid", "tiny"):
        assert get_config(name).present_slots == (0, 1)


def test_prefix_len_for():
    cfg = get_config("pi05_libero")
    assert cfg.prefix_len_for(E0) == 968 == cfg.prefix_len
    assert cfg.prefix_len_for(VARIANTS["e2"]) == 712
    assert cfg.prefix_len_for(VARIANTS["siglip_batched"]) == 968
