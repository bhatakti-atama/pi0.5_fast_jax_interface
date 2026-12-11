"""Engine options: each lossless optimization as a named switch, so E0 and every partial
variant run from the same code (and the sweep can compare them in one Colab session).

Options change the compiled program, never the weights: engines with different options can
share one copy of the parameters on the device.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineOptions:
    # E2 / B1: drop camera slots the config marks absent (Pi05Config.present_slots) before
    # SigLIP. Their tokens were masked out anyway, so no valid token ever read them.
    skip_absent_slots: bool = True
    # Folded in from E1: run the remaining slots through SigLIP as one batch. One pass over
    # SigLIP's weights instead of one per slot, and bigger matmuls for the MXU.
    siglip_batched: bool = True
    # E3 / B2: run each prompt at the smallest of Pi05Config.token_buckets that holds its real
    # tokens, instead of always at 200. The cut-off tokens are padding (mask False), which no
    # valid token ever attended to. Applied on the host by Pi05Engine; the model code is unchanged.
    prompt_buckets: bool = True
    # E9: compute every adaRMS modulation (time embedding @ kernel + bias) once per step count,
    # ahead of time, and pass the table into the compiled program. Each denoising step then reads
    # a 3072-value row per norm instead of a [1024, 3072] kernel: 0.23 GB less per step (results
    # § "Denoising step breakdown"). Lossless: the modulation depends only on the time, and the
    # times are fixed by num_steps, so the same ops on the same values build the table.
    precompute_adarms: bool = True


# openpi's structure, exactly
E0 = EngineOptions(skip_absent_slots=False, siglip_batched=False, prompt_buckets=False, precompute_adarms=False)

_NO_E9 = dict(precompute_adarms=False)
VARIANTS: dict[str, EngineOptions] = {
    "e0": E0,
    "skip_absent": EngineOptions(skip_absent_slots=True, siglip_batched=False, prompt_buckets=False, **_NO_E9),
    "siglip_batched": EngineOptions(skip_absent_slots=False, siglip_batched=True, prompt_buckets=False, **_NO_E9),
    "e2": EngineOptions(prompt_buckets=False, **_NO_E9),
    "e3": EngineOptions(**_NO_E9),
    "e9": EngineOptions(),
}


def get_options(name: str) -> EngineOptions:
    try:
        return VARIANTS[name]
    except KeyError:
        raise KeyError(f"unknown variant {name!r}; known: {list(VARIANTS)}") from None


def name_of(opts: EngineOptions) -> str:
    """The variant name for these options (for result metadata), or "custom"."""
    return next((name for name, o in VARIANTS.items() if o == opts), "custom")
