"""Gemma transformer layers: the language model (Gemma 2B) and the action expert (gemma_300m).

π0.5 has two transformer stacks of the same depth (18) that take turns:
- the **prefix** pass runs Gemma 2B over image + text tokens once, and keeps each
  layer's keys and values (the KV cache);
- every **denoising step** runs the action expert over the action tokens only, and
  those tokens attend to the cached prefix keys/values plus their own.
openpi implements both as one flax module that can run either expert or both; at
inference it only ever runs one at a time, so the engine has two plain functions.

Copied from openpi's models/gemma.py (RMSNorm, Attention, FeedForward, Block,
_apply_rope, _gated_residual) with the same dtypes at every step. Einsum letters
follow openpi: B batch, T query length, S key length, N query heads, K kv heads,
G query heads per kv head, H head dim, D width.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from models.pi05.config import GemmaConfig

BIG_NEG = -2.3819763e38  # openpi's masked-logit value (gemma/modules.py)


def make_attn_mask(input_mask: jax.Array, ar_mask: jax.Array) -> jax.Array:
    """Who may attend to whom, from openpi's pi0.py::make_attn_mask (big_vision's rule).

    A token may attend to every *valid* token whose running count of ar_mask is <= its own.
    ar_mask all False → everyone sees everyone (images + text). A True starts a new block
    that earlier tokens can't see (the action tokens).
    """
    ar_mask = jnp.broadcast_to(ar_mask, input_mask.shape)
    cumsum = jnp.cumsum(ar_mask, axis=1)
    attn = cumsum[:, None, :] <= cumsum[:, :, None]
    valid = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn, valid)


def rms_norm(x: jax.Array, scale: jax.Array) -> jax.Array:
    """openpi RMSNorm without conditioning: normalize in float32, scale by (1 + scale), back to x's dtype."""
    var = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
    normed = x * jnp.reciprocal(jnp.sqrt(var + 1e-6))  # bf16 * f32 → f32
    # (1 + scale) is computed in the parameter's dtype (bf16) *before* meeting the f32
    # value, exactly as in openpi. Doing it in f32 would round differently.
    return (normed * (1 + scale)).astype(x.dtype)


def ada_modulation(cond: jax.Array, kernel: jax.Array, bias: jax.Array, dtype) -> jax.Array:
    """The adaRMS Dense layer: time embedding `cond` [B, W] → modulation [B, 3W] in `dtype` (bf16).

    This is the expensive half of adaRMS: it reads a [W, 3W] kernel. Its input depends only on
    the denoising time, so E9 calls it once per step count, ahead of time (see model.adarms_table).
    """
    return jnp.dot(cond.astype(dtype), kernel.astype(dtype)) + bias.astype(dtype)


def ada_rms_apply(x: jax.Array, modulation: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The cheap half of adaRMS: normalize x [B, S, W] and scale/shift it by a given modulation [B, 3W].

    Returns (normed x in x's dtype, gate [B, 1, W]).
    """
    dt = x.dtype
    scale, shift, gate = jnp.split(modulation[:, None, :], 3, axis=-1)
    var = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
    normed = x * jnp.reciprocal(jnp.sqrt(var + 1e-6))
    return (normed * (1 + scale) + shift).astype(dt), gate


def ada_rms_norm(x: jax.Array, cond: jax.Array, kernel: jax.Array, bias: jax.Array) -> tuple[jax.Array, jax.Array]:
    """openpi adaptive RMSNorm (adaRMS): the denoising time step sets the scale, shift and gate.

    A Dense layer (run in x's dtype, bf16) turns the time embedding `cond` [B, W] into
    3 vectors; the normalized x is scaled and shifted by them, and `gate` later scales
    the layer's residual update. That's how every layer of the action expert knows how
    noisy its input is. Split into `ada_modulation` + `ada_rms_apply` so E9 can run the
    first half ahead of time; the math is the same code either way.
    """
    return ada_rms_apply(x, ada_modulation(cond, kernel, bias, x.dtype))


def apply_rope(x: jax.Array, positions: jax.Array, max_wavelength: int = 10_000) -> jax.Array:
    """Rotary position embedding on [B, L, heads, H]: rotate pairs of features by position-dependent angles.

    Computed in float32 and returned in x's dtype (openpi's _apply_rope).
    """
    d = x.shape[-1]
    freq_exponents = (2.0 / d) * jnp.arange(d // 2, dtype=jnp.float32)
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None] / timescale[None, None, :]
    radians = radians[..., None, :]  # broadcast over heads
    sin, cos = jnp.sin(radians), jnp.cos(radians)
    x1, x2 = jnp.split(x, 2, axis=-1)
    res = jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return res.astype(x.dtype)


def _qkv(lp: dict, x: jax.Array, positions: jax.Array, head_dim: int):
    """Queries, keys, values for one layer, with RoPE applied and queries pre-scaled."""
    dt = x.dtype
    q = jnp.einsum("BTD,NDH->BTNH", x, lp["q"].astype(dt))
    k, v = jnp.einsum("BSD,2KDH->2BSKH", x, lp["kv"].astype(dt))
    q = apply_rope(q, positions)
    q = q * head_dim**-0.5
    k = apply_rope(k, positions)
    return q, k, v


def _attend(lp: dict, q, k, v, mask: jax.Array, num_kv_heads: int) -> jax.Array:
    """Grouped-query attention: N query heads share K key/value heads (here 8 share 1: MQA).

    mask is [B, T, S]. Logits are accumulated in float32 (`preferred_element_type`),
    then the probabilities go back to bf16 before multiplying the values.
    """
    dt = q.dtype
    b, t, n, h = q.shape
    q = q.reshape(b, t, num_kv_heads, n // num_kv_heads, h)  # B T (K G) H -> B T K G H
    logits = jnp.einsum("BTKGH,BSKH->BKGTS", q, k, preferred_element_type=jnp.float32)
    logits = jnp.where(mask[:, None, None, :, :], logits, BIG_NEG)
    probs = jax.nn.softmax(logits, axis=-1).astype(dt)
    enc = jnp.einsum("BKGTS,BSKH->BTKGH", probs, v).reshape(b, t, n, h)
    return jnp.einsum("BTNH,NHD->BTD", enc, lp["o"].astype(dt))


def _mlp(lp: dict, x: jax.Array) -> jax.Array:
    """Gated MLP: gelu(x·W_gate) * (x·W_up), then ·W_down. All in bf16 (openpi FeedForward)."""
    dt = x.dtype
    gate = jax.nn.gelu(jnp.dot(x, lp["gating"][0].astype(dt)))  # approximate=True, flax nn.gelu default
    up = jnp.dot(x, lp["gating"][1].astype(dt))
    return jnp.dot(gate * up, lp["linear"].astype(dt))


def prefix_forward(p: dict, cfg: GemmaConfig, x: jax.Array, mask: jax.Array, positions: jax.Array):
    """Run Gemma 2B over the prefix and return every layer's keys and values.

    x: [B, T, D] bf16; mask: [B, T, T]; positions: [B, T]. Returns (k, v), each
    [layers, B, T, kv_heads, H] bf16: the KV cache the denoising steps attend to.
    The final layer's output tokens aren't needed (nothing reads them), so the final
    norm is skipped.
    """
    x = x.astype(jnp.bfloat16)

    def layer(x, lp):
        y = rms_norm(x, lp["attn_norm"])
        q, k, v = _qkv(lp, y, positions, cfg.head_dim)
        x = x + _attend(lp, q, k, v, mask, cfg.num_kv_heads)
        y = rms_norm(x, lp["mlp_norm"])
        x = x + _mlp(lp, y)
        return x, (k, v)

    # E0 keeps openpi's structure: one scan over the 18 stacked layers (spec §4.3 B8).
    _, (k, v) = jax.lax.scan(layer, x, p["layers"])
    return k, v


def suffix_forward(p: dict, cfg: GemmaConfig, x: jax.Array, adarms_cond: jax.Array | None, kv_cache, mask: jax.Array,
                   positions: jax.Array, modulation: tuple[jax.Array, jax.Array] | None = None) -> jax.Array:
    """One action-expert pass over the action tokens, attending to the cached prefix.

    x: [B, S, D] action tokens; adarms_cond: [B, D] time embedding (float32);
    kv_cache: (k, v) from `prefix_forward`; mask: [B, S, P + S]; positions: [B, S].
    Returns the final-normed output tokens [B, S, D] bf16.

    Every layer's norms are adaRMS (conditioned on the time step), and each residual
    update is scaled by that norm's `gate` (openpi's _gated_residual).

    `modulation` (E9): this step's precomputed adaRMS modulations, ([depth, 2, 3W], [3W]) with
    index 0/1 of the `2` axis = attn_norm/mlp_norm. When given, no adaRMS kernel is read and
    `adarms_cond` is unused; each layer just normalizes with its row (model.adarms_table).
    """
    x = x.astype(jnp.bfloat16)  # openpi's llm casts every expert's input to bf16
    b = x.shape[0]

    def norm(x, lp_norm, mod):
        if mod is None:
            return ada_rms_norm(x, adarms_cond, lp_norm["kernel"], lp_norm["bias"])
        # The table has one row per step, shared by every request: broadcast it over the batch.
        return ada_rms_apply(x, jnp.broadcast_to(mod, (b, mod.shape[-1])))

    def layer(x, inputs):
        lp, cache_k, cache_v, mod = inputs
        y, gate = norm(x, lp["attn_norm"], None if mod is None else mod[0])
        q, k, v = _qkv(lp, y, positions, cfg.head_dim)
        # Keys/values = the prefix's (cached) followed by the action tokens' own.
        k = jnp.concatenate([cache_k, k], axis=1)
        v = jnp.concatenate([cache_v, v], axis=1)
        x = x + _attend(lp, q, k, v, mask, cfg.num_kv_heads) * gate
        y, gate = norm(x, lp["mlp_norm"], None if mod is None else mod[1])
        x = x + _mlp(lp, y) * gate
        return x, None

    layer_mods, final_mod = (None, None) if modulation is None else modulation
    layers = p["layers"]
    if modulation is not None:
        # Leave the adaRMS kernels out of what the scan slices, so the program has no use for them.
        layers = {k: v for k, v in layers.items() if k not in ("attn_norm", "mlp_norm")}
        layers["attn_norm"] = layers["mlp_norm"] = None
    # E0: scan over the stacked layers, with each layer's cache slice fed alongside its weights
    # (and, for E9, its [2, 3W] slice of this step's modulation table).
    x, _ = jax.lax.scan(layer, x, (layers, kv_cache[0], kv_cache[1], layer_mods))
    out, _ = norm(x, p["final_norm"], final_mod)
    return out
