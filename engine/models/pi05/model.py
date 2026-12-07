"""The π0.5 forward pass: image + text prefix once, then 10 denoising steps of the action expert.

Mirrors openpi's models/pi0.py (`embed_prefix`, `embed_suffix`, `sample_actions`) with
`pi05=True`. Spec §4.1 walks through the steps.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from models.pi05 import gemma, siglip
from models.pi05.config import Pi05Config


class Inputs(NamedTuple):
    """Model inputs on the device, with a leading batch axis of 1 (a JAX pytree)."""

    images: jax.Array  # f32 [B, 3, 224, 224, 3], slot order base / left wrist / right wrist
    image_masks: jax.Array  # bool [B, 3]
    tokens: jax.Array  # i32 [B, 200]
    token_mask: jax.Array  # bool [B, 200]
    state: jax.Array  # f32 [B, 32] (π0.5 reads the state only through the prompt, when at all)


def inputs_from_numpy(mi) -> Inputs:
    """parity_data.ModelInputs (no batch axis) → Inputs with a batch axis of 1."""
    return Inputs(*(jnp.asarray(np.asarray(a))[None] for a in (mi.images, mi.image_masks, mi.tokens, mi.token_mask, mi.state)))


def embed_prefix(params: dict, cfg: Pi05Config, inp: Inputs):
    """Image tokens for each camera slot, then the prompt's token embeddings.

    Returns (tokens bf16 [B, S, 2048], input_mask bool [B, S], ar_mask bool [S]).
    A blank slot's 256 tokens are still computed and kept, just masked out: that's
    openpi's behavior and bottleneck B1, left for E2.
    """
    tokens, masks = [], []
    # One SigLIP call per slot, like openpi (E0 fidelity; batching the 3 is a later step).
    for slot in range(cfg.num_slots):
        img_tokens = siglip.encode_image(params["siglip"], cfg.siglip, inp.images[:, slot])
        tokens.append(img_tokens)
        masks.append(jnp.repeat(inp.image_masks[:, slot : slot + 1], img_tokens.shape[1], axis=1))
    # Text: look up each token's embedding row, scaled by sqrt(width) (Gemma's convention).
    emb = params["embed"][inp.tokens]
    emb = emb * jnp.sqrt(cfg.llm.width).astype(emb.dtype)
    tokens.append(emb.astype(jnp.bfloat16))
    masks.append(inp.token_mask)
    tokens = jnp.concatenate(tokens, axis=1)
    input_mask = jnp.concatenate(masks, axis=1)
    ar_mask = jnp.zeros((tokens.shape[1],), jnp.bool_)  # full attention among images and text
    return tokens, input_mask, ar_mask


def compute_prefix(params: dict, cfg: Pi05Config, inp: Inputs):
    """The prefix pass: returns (kv_cache, prefix_mask). Runs once per inference."""
    tokens, input_mask, ar_mask = embed_prefix(params, cfg, inp)
    mask = gemma.make_attn_mask(input_mask, ar_mask)
    # Positions count only real tokens: padding doesn't advance the position (RoPE input).
    positions = jnp.cumsum(input_mask, axis=1) - 1
    kv_cache = gemma.prefix_forward(params["llm"], cfg.llm, tokens, mask, positions)
    return kv_cache, input_mask
