"""SigLIP So400m/14: the image encoder. One 224x224 image → 256 tokens of width 2048.

How a ViT sees an image (primer §1.2): cut it into 14x14-pixel patches (224/14 = 16,
so 16 x 16 = 256 patches), turn each patch into a vector (a convolution whose stride
equals its size does exactly that), add a learned position vector per patch, then
run 27 transformer layers over the 256 patch tokens. A final "head" projects the
1152-wide tokens to 2048, the language model's width, so they can sit in the same
sequence as the text tokens.

Copied from openpi's models/siglip.py (`_Module` with pool_type="none", posemb="learn",
dtype_mm=bfloat16) and flax's LayerNorm / MultiHeadDotProductAttention / Dense, number
for number. Where precision changes, the comment says so: those are the places where a
"same math" reimplementation silently drifts.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from models.pi05.config import SiglipConfig

_LN_EPS = 1e-6  # flax LayerNorm default


def layer_norm(x: jax.Array, scale: jax.Array, bias: jax.Array) -> jax.Array:
    """flax `nn.LayerNorm(dtype=x.dtype)`: statistics in float32, result back in x's dtype.

    flax computes the variance as E[x²] − E[x]² ("fast variance"), clipped at 0, and
    multiplies by rsqrt(var + eps) * scale. Copying that formula exactly (not the
    textbook E[(x − mean)²]) keeps rounding identical.
    """
    x32 = x.astype(jnp.float32)
    mean = jnp.mean(x32, axis=-1, keepdims=True)
    mean_sq = jnp.mean(jnp.square(x32), axis=-1, keepdims=True)
    var = jnp.maximum(0.0, mean_sq - jnp.square(mean))
    mul = jax.lax.rsqrt(var + _LN_EPS) * scale.astype(jnp.float32)
    y = (x32 - mean) * mul + bias.astype(jnp.float32)
    return y.astype(x.dtype)


def _dense(x, kernel, bias, contract: int = 1):
    """flax `Dense`/`DenseGeneral(dtype=bf16)`: inputs, kernel and bias all cast to bf16 first.

    `contract` = how many trailing axes of x are summed against the leading axes of the kernel.
    """
    dt = jnp.bfloat16
    y = jax.lax.dot_general(
        x.astype(dt), kernel.astype(dt),
        ((tuple(range(x.ndim - contract, x.ndim)), tuple(range(contract))), ((), ())),
    )
    return y + bias.astype(dt)


def _attention(lp: dict, x: jax.Array, num_heads: int) -> jax.Array:
    """flax `MultiHeadDotProductAttention(dtype=bf16)` self-attention, no mask (all 256 patches see each other)."""
    q = _dense(x, lp["q"]["kernel"], lp["q"]["bias"])  # [B, T, heads, head_dim]
    k = _dense(x, lp["k"]["kernel"], lp["k"]["bias"])
    v = _dense(x, lp["v"]["kernel"], lp["v"]["bias"])
    depth = q.shape[-1]
    q = q / jnp.sqrt(depth).astype(q.dtype)  # flax scales the query before the dot product, in bf16
    logits = jnp.einsum("...qhd,...khd->...hqk", q, k)  # bf16, as in flax (no float32 accumulation request)
    probs = jax.nn.softmax(logits).astype(q.dtype)
    out = jnp.einsum("...hqk,...khd->...qhd", probs, v)
    return _dense(out, lp["o"]["kernel"], lp["o"]["bias"], contract=2)  # merge heads back to width


def _encoder_layer(x: jax.Array, lp: dict, num_heads: int) -> jax.Array:
    """One pre-LN transformer layer: x + attn(LN(x)), then x + mlp(LN(x))."""
    y = layer_norm(x, lp["ln1"]["scale"], lp["ln1"]["bias"])
    x = x + _attention(lp, y, num_heads)
    y = layer_norm(x, lp["ln2"]["scale"], lp["ln2"]["bias"])
    y = _dense(y, lp["mlp1"]["kernel"], lp["mlp1"]["bias"])
    y = jax.nn.gelu(y)  # approximate=True (tanh form): flax's nn.gelu default
    y = _dense(y, lp["mlp2"]["kernel"], lp["mlp2"]["bias"])
    return x + y


def encode_image(p: dict, cfg: SiglipConfig, image: jax.Array) -> jax.Array:
    """[B, H, W, 3] float32 in [-1, 1] → [B, (H/patch)², out_dim] bf16 image tokens."""
    # Patch embedding and position embedding in float32 (openpi: "a bit safer"), then bf16.
    image = image.astype(jnp.float32)
    x = jax.lax.conv_general_dilated(
        image, p["patch"]["kernel"].astype(jnp.float32),
        window_strides=(cfg.patch, cfg.patch), padding="VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    ) + p["patch"]["bias"].astype(jnp.float32)
    b, h, w, c = x.shape
    x = x.reshape(b, h * w, c) + p["pos_emb"].astype(jnp.float32)
    x = x.astype(jnp.bfloat16)

    # The 27 layers' weights are stacked along axis 0; lax.scan feeds one slice per
    # iteration (primer §3: scan = a compiled loop, so XLA compiles one layer, not 27).
    def body(x, lp):
        return _encoder_layer(x, lp, cfg.num_heads), None

    x, _ = jax.lax.scan(body, x, p["layers"])
    x = layer_norm(x, p["final_ln"]["scale"], p["final_ln"]["bias"])
    return _dense(x, p["head"]["kernel"], p["head"]["bias"])
