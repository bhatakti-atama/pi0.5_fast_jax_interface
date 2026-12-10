"""E3 / B2: prompt-length buckets.

The tokenizer pads every prompt to max_token_len (200) tokens, with token_mask False after the
real tokens. Those padding tokens behave like E2's absent camera slot:
  - as attention keys they are masked out, so their softmax weight is exactly 0;
  - they sit after every real token and add 0 to cumsum(token_mask), so every real token and
    every action token keeps its RoPE position;
  - the suffix reads the KV cache only where the prefix mask is True.
So cutting them off changes only the matmul shapes, not the math, and still saves the work of
running ~150-180 padding tokens through all 18 Gemma layers.

JAX compiles one program per input shape. Cutting to the exact prompt length would mean a new
compile for almost every new length, so instead the prompt is cut to the smallest of a few fixed
lengths (the config's token_buckets) that holds it. A few shapes means a few programs, and the
engine compiles them all at load time (Pi05Engine.warmup).

This module is plain numpy, with no JAX: it runs on the host, once per request, in microseconds.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from parity_data import ModelInputs


def pick_bucket(n_real: int, buckets: tuple[int, ...]) -> int:
    """The smallest bucket that holds n_real tokens. buckets must be sorted (the config checks)."""
    if n_real < 1:
        raise ValueError(f"a prompt has at least 1 real token (BOS); got {n_real}")
    for b in buckets:
        if n_real <= b:
            return b
    raise ValueError(f"{n_real} real tokens don't fit the largest bucket {buckets[-1]}")


def real_length(token_mask: np.ndarray) -> int:
    """How many tokens the prompt really uses: the index after the last True.

    Only padding at the end can be cut off. A False before a True means a gap in the middle,
    which a caller's own preprocessing could produce; trimming after the last True still keeps
    every real token, but the mask is not in the tokenizer's format, so refuse it rather than guess.
    """
    m = np.asarray(token_mask, bool)
    n = int(m.sum())
    if not m[:n].all():
        raise ValueError("token_mask must be all real tokens first, then padding (found a gap)")
    return n


def trim_to_bucket(mi: ModelInputs, bucket: int) -> ModelInputs:
    """A copy of mi with tokens / token_mask cut to bucket. Everything else is unchanged."""
    n = real_length(mi.token_mask)
    if n > bucket:
        raise ValueError(f"trimming to {bucket} tokens would drop real tokens (the prompt has {n})")
    return dataclasses.replace(mi, tokens=mi.tokens[:bucket], token_mask=mi.token_mask[:bucket])
