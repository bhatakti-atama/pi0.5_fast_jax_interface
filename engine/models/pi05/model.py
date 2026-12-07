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


def _linear(x: jax.Array, p: dict) -> jax.Array:
    """flax nnx.Linear with no dtype set: input, kernel and bias are promoted to a common dtype.

    So a float32 input against bf16 weights computes in float32 (the action and time
    projections), while a bf16 input stays bf16 (the output projection).
    """
    dt = jnp.promote_types(x.dtype, p["kernel"].dtype)
    return jnp.dot(x.astype(dt), p["kernel"].astype(dt)) + p["bias"].astype(dt)


def posemb_sincos(t: jax.Array, dim: int, min_period: float, max_period: float) -> jax.Array:
    """Sine-cosine embedding of the scalar time step t in [0, 1] (openpi pi0.py::posemb_sincos)."""
    fraction = jnp.linspace(0.0, 1.0, dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    arg = jnp.einsum("i,j->ij", t, 1.0 / period * 2 * jnp.pi, precision=jax.lax.Precision.HIGHEST)
    return jnp.concatenate([jnp.sin(arg), jnp.cos(arg)], axis=-1)


def embed_suffix(params: dict, cfg: Pi05Config, x_t: jax.Array, t: jax.Array):
    """Action tokens and the time conditioning for one denoising step.

    x_t: [B, H, 32] float32 noisy actions; t: [B] time (1 = pure noise, 0 = clean actions).
    Returns (tokens [B, H, W] float32, input_mask [B, H], ar_mask [H], adarms_cond [B, W] float32).
    In π0.5 the time doesn't get mixed into the tokens; it goes to every adaRMS norm instead.
    """
    tokens = _linear(x_t, params["action_in"])  # f32: x_t is f32
    t_emb = posemb_sincos(t, cfg.expert.width, min_period=4e-3, max_period=4.0)
    t_emb = jax.nn.silu(_linear(t_emb, params["time_mlp_in"]))  # nnx.swish = silu
    cond = jax.nn.silu(_linear(t_emb, params["time_mlp_out"]))
    input_mask = jnp.ones(tokens.shape[:2], jnp.bool_)
    # The first action token starts a new attention block: the prefix can't see the actions.
    ar_mask = jnp.array([True] + [False] * (cfg.action_horizon - 1))
    return tokens, input_mask, ar_mask, cond


def velocity(params: dict, cfg: Pi05Config, kv_cache, prefix_mask: jax.Array, x_t: jax.Array, time: jax.Array):
    """The action expert's predicted velocity v(x_t, t): which way to move the noisy actions."""
    b = x_t.shape[0]
    tokens, suffix_mask, suffix_ar_mask, cond = embed_suffix(params, cfg, x_t, jnp.broadcast_to(time, (b,)))
    suffix_attn = gemma.make_attn_mask(suffix_mask, suffix_ar_mask)  # actions among themselves
    prefix_attn = jnp.repeat(prefix_mask[:, None, :], tokens.shape[1], axis=1)  # actions → valid prefix tokens
    mask = jnp.concatenate([prefix_attn, suffix_attn], axis=-1)  # [B, H, P + H]
    positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
    out = gemma.suffix_forward(params["expert"], cfg.expert, tokens, cond, kv_cache, mask, positions)
    return _linear(out[:, -cfg.action_horizon :], params["action_out"])  # bf16


def sample_actions(params: dict, cfg: Pi05Config, inp: Inputs, noise: jax.Array, *, num_steps: int) -> jax.Array:
    """Flow matching: start from noise at t = 1 and take `num_steps` Euler steps to t = 0 (primer §1.4).

    Returns the model's actions [B, H, 32] float32 (before un-normalizing; see preprocess.py).
    """
    kv_cache, prefix_mask = compute_prefix(params, cfg, inp)
    dt = -1.0 / num_steps

    def step(carry):
        x_t, time = carry
        v_t = velocity(params, cfg, kv_cache, prefix_mask, x_t, time)
        # dt * v_t stays bf16 (v_t is bf16), then adds to float32 x_t: openpi's exact rounding.
        return x_t + dt * v_t, time + dt

    def cond(carry):
        _, time = carry
        return time >= -dt / 2  # float condition, robust to rounding (openpi)

    # E0 keeps openpi's while_loop with a data-dependent float condition (spec §4.3 B5;
    # E1 replaces it with a fixed-trip loop the compiler can see through).
    x_0, _ = jax.lax.while_loop(cond, step, (noise.astype(jnp.float32), jnp.float32(1.0)))
    return x_0


def make_sample_fn(cfg: Pi05Config, num_steps: int):
    """Jitted (params, inputs, noise) → actions, with num_steps fixed at trace time."""
    return jax.jit(lambda params, inp, noise: sample_actions(params, cfg, inp, noise, num_steps=num_steps))
