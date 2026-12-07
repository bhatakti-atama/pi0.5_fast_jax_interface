"""Load openpi's π0.5 checkpoint into the engine's own parameter tree.

A checkpoint is just named arrays ("PaliGemma/llm/layers/mlp/linear" → an
18 × 16384 × 2048 float32 array). This file does three things:

1. **Read** the arrays with orbax (the library openpi saved them with), on the host.
2. **Cast** float32 → bfloat16 on the host, before anything touches the device:
   the checkpoint is 12.4 GB in float32, 6.2 GB in bf16 (spec §3), and the cast
   on the host means the device only ever holds bf16 weights.
3. **Rename** openpi's flax-generated names to short engine names (table below).

Layers stay *stacked*: openpi stores all 18 Gemma layers as one array with a
leading layer axis (because it builds them with `nn.scan`), and E0 keeps that on
purpose. Slicing one layer out of such a stack inside the layer loop is the
`dynamic-slice` cost Phase 1 found (spec §4.3 B8); E1 is where it changes.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

from models.pi05.config import Pi05Config

Params = dict  # nested dict of arrays, keyed by the engine names below

# --- engine name ← openpi name (both relative; openpi's leading "params/" and trailing "/value" are dropped)
_SIGLIP_LAYER = {
    "ln1": "LayerNorm_0",
    "ln2": "LayerNorm_1",
    "q": "MultiHeadDotProductAttention_0/query",
    "k": "MultiHeadDotProductAttention_0/key",
    "v": "MultiHeadDotProductAttention_0/value",
    "o": "MultiHeadDotProductAttention_0/out",
    "mlp1": "MlpBlock_0/Dense_0",
    "mlp2": "MlpBlock_0/Dense_1",
}


def _name_map() -> dict[str, str]:
    m: dict[str, str] = {}
    img = "PaliGemma/img"
    for kb in ("kernel", "bias"):
        m[f"siglip/patch/{kb}"] = f"{img}/embedding/{kb}"
        m[f"siglip/head/{kb}"] = f"{img}/head/{kb}"
        for ours, theirs in _SIGLIP_LAYER.items():
            if ours in ("ln1", "ln2"):
                continue
            m[f"siglip/layers/{ours}/{kb}"] = f"{img}/Transformer/encoderblock/{theirs}/{kb}"
    for sb in ("scale", "bias"):
        for ours in ("ln1", "ln2"):
            m[f"siglip/layers/{ours}/{sb}"] = f"{img}/Transformer/encoderblock/{_SIGLIP_LAYER[ours]}/{sb}"
        m[f"siglip/final_ln/{sb}"] = f"{img}/Transformer/encoder_norm/{sb}"
    m["siglip/pos_emb"] = f"{img}/pos_embedding"

    llm = "PaliGemma/llm"
    m["embed"] = f"{llm}/embedder/input_embedding"
    # Gemma 2B (expert 0 in openpi: names without a suffix)
    m["llm/layers/attn_norm"] = f"{llm}/layers/pre_attention_norm/scale"
    m["llm/layers/mlp_norm"] = f"{llm}/layers/pre_ffw_norm/scale"
    m["llm/final_norm"] = f"{llm}/final_norm/scale"
    # Action expert (expert 1 in openpi: names end in "_1"); its norms are adaRMS (a Dense on the time embedding)
    for kb in ("kernel", "bias"):
        m[f"expert/layers/attn_norm/{kb}"] = f"{llm}/layers/pre_attention_norm_1/Dense_0/{kb}"
        m[f"expert/layers/mlp_norm/{kb}"] = f"{llm}/layers/pre_ffw_norm_1/Dense_0/{kb}"
        m[f"expert/final_norm/{kb}"] = f"{llm}/final_norm_1/Dense_0/{kb}"
    for stack, suffix in (("llm", ""), ("expert", "_1")):
        m[f"{stack}/layers/q"] = f"{llm}/layers/attn/q_einsum{suffix}/w"
        m[f"{stack}/layers/kv"] = f"{llm}/layers/attn/kv_einsum{suffix}/w"
        m[f"{stack}/layers/o"] = f"{llm}/layers/attn/attn_vec_einsum{suffix}/w"
        m[f"{stack}/layers/gating"] = f"{llm}/layers/mlp{suffix}/gating_einsum"
        m[f"{stack}/layers/linear"] = f"{llm}/layers/mlp{suffix}/linear"
    for ours, theirs in (("action_in", "action_in_proj"), ("action_out", "action_out_proj"),
                         ("time_mlp_in", "time_mlp_in"), ("time_mlp_out", "time_mlp_out")):
        for kb in ("kernel", "bias"):
            m[f"{ours}/{kb}"] = f"{theirs}/{kb}"
    return m


NAME_MAP = _name_map()


def expected_shapes(cfg: Pi05Config) -> dict[str, tuple[int, ...]]:
    """Flat engine name → shape, derived from the config alone (no checkpoint needed)."""
    s, g, e = cfg.siglip, cfg.llm, cfg.expert
    sd, sw, sh = s.depth, s.width, s.num_heads
    shp = {
        "siglip/patch/kernel": (s.patch, s.patch, 3, sw),
        "siglip/patch/bias": (sw,),
        "siglip/pos_emb": (1, s.num_patches, sw),
        "siglip/final_ln/scale": (sw,),
        "siglip/final_ln/bias": (sw,),
        "siglip/head/kernel": (sw, s.out_dim),
        "siglip/head/bias": (s.out_dim,),
        "siglip/layers/o/kernel": (sd, sh, sw // sh, sw),
        "siglip/layers/o/bias": (sd, sw),
        "siglip/layers/mlp1/kernel": (sd, sw, s.mlp_dim),
        "siglip/layers/mlp1/bias": (sd, s.mlp_dim),
        "siglip/layers/mlp2/kernel": (sd, s.mlp_dim, sw),
        "siglip/layers/mlp2/bias": (sd, sw),
        "embed": (cfg.vocab_size, g.width),
        "llm/final_norm": (g.width,),
        "expert/final_norm/kernel": (e.width, 3 * e.width),
        "expert/final_norm/bias": (3 * e.width,),
        "action_in/kernel": (cfg.action_dim, e.width),
        "action_in/bias": (e.width,),
        "action_out/kernel": (e.width, cfg.action_dim),
        "action_out/bias": (cfg.action_dim,),
        "time_mlp_in/kernel": (e.width, e.width),
        "time_mlp_in/bias": (e.width,),
        "time_mlp_out/kernel": (e.width, e.width),
        "time_mlp_out/bias": (e.width,),
    }
    for ln in ("ln1", "ln2"):
        shp[f"siglip/layers/{ln}/scale"] = (sd, sw)
        shp[f"siglip/layers/{ln}/bias"] = (sd, sw)
    for p in ("q", "k", "v"):
        shp[f"siglip/layers/{p}/kernel"] = (sd, sw, sh, sw // sh)
        shp[f"siglip/layers/{p}/bias"] = (sd, sh, sw // sh)
    for stack, c in (("llm", g), ("expert", e)):
        L = c.depth
        shp[f"{stack}/layers/q"] = (L, c.num_heads, c.width, c.head_dim)
        shp[f"{stack}/layers/kv"] = (L, 2, c.num_kv_heads, c.width, c.head_dim)
        shp[f"{stack}/layers/o"] = (L, c.num_heads, c.head_dim, c.width)
        shp[f"{stack}/layers/gating"] = (L, 2, c.width, c.mlp_dim)
        shp[f"{stack}/layers/linear"] = (L, c.mlp_dim, c.width)
    shp["llm/layers/attn_norm"] = (g.depth, g.width)
    shp["llm/layers/mlp_norm"] = (g.depth, g.width)
    for n in ("attn_norm", "mlp_norm"):
        shp[f"expert/layers/{n}/kernel"] = (e.depth, e.width, 3 * e.width)
        shp[f"expert/layers/{n}/bias"] = (e.depth, 3 * e.width)
    return shp


def flatten(params: Params, prefix: str = "") -> dict:
    """{"a": {"b": x}} → {"a/b": x}."""
    out = {}
    for k, v in params.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "/"))
        else:
            out[key] = v
    return out


def unflatten(flat: dict) -> Params:
    out: dict = {}
    for key, v in flat.items():
        node = out
        *parents, leaf = key.split("/")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = v
    return out


def from_openpi_tree(flat: dict) -> Params:
    """Rename a flat {openpi name: value} dict to the engine tree. Every openpi name must map exactly once."""
    missing = [theirs for theirs in NAME_MAP.values() if theirs not in flat]
    extra = sorted(set(flat) - set(NAME_MAP.values()))
    if missing or extra:
        raise ValueError(f"checkpoint names don't match the engine map: missing={missing[:5]} extra={extra[:5]}")
    return unflatten({ours: flat[theirs] for ours, theirs in NAME_MAP.items()})


def _metadata_tree(params_dir: Path):
    with ocp.PyTreeCheckpointer() as ckptr:
        meta = ckptr.metadata(Path(params_dir))
    return meta.item_metadata.tree if hasattr(meta, "item_metadata") else meta


def read_openpi_arrays(params_dir: Path, keys: list[str] | None = None, dtype=None) -> dict[str, np.ndarray]:
    """Read checkpoint arrays into host memory as numpy, optionally casting to `dtype` while reading.

    `keys` are openpi names without "params/" and "/value" (None = all). Reading only some
    keys (orbax's partial restore) avoids pulling the whole 12.4 GB float32 file into RAM.
    """
    tree = _metadata_tree(params_dir)
    disk = flatten(tree)  # on-disk names, e.g. "params/PaliGemma/.../bias[/value]"
    # Checkpoints saved from nnx state (pi05_libero) end every name in "/value"; others (pi05_droid)
    # don't. Like openpi's restore_params, strip it only when every name has it.
    has_value = all(k.endswith("/value") for k in disk)

    def short(disk_key: str) -> str:
        k = disk_key[len("params/"):]
        return k[: -len("/value")] if has_value else k

    by_short = {short(k): k for k in disk}
    wanted = list(by_short) if keys is None else keys
    item = unflatten({by_short[k]: disk[by_short[k]] for k in wanted})
    restore_args = jax.tree.map(lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray, dtype=dtype), item)
    with ocp.PyTreeCheckpointer() as ckptr:
        restored = ckptr.restore(
            Path(params_dir),
            args=ocp.args.PyTreeRestore(item=item, restore_args=restore_args, partial_restore=keys is not None),
        )
    return {short(k): np.asarray(v) for k, v in flatten(restored).items()}


def load_params(ckpt_params_dir: Path, cfg: Pi05Config, dtype=jnp.bfloat16) -> Params:
    """Checkpoint → engine tree on the default device, all weights in `dtype` (bf16, like openpi)."""
    flat = read_openpi_arrays(ckpt_params_dir, dtype=dtype)  # cast happens on the host, during the read
    params = from_openpi_tree(flat)
    exp = expected_shapes(cfg)
    for k, v in flatten(params).items():
        if v.shape != exp[k]:
            raise ValueError(f"{k}: checkpoint shape {v.shape} doesn't match config {cfg.name} ({exp[k]})")
    return jax.device_put(params)


def random_params(cfg: Pi05Config, key: jax.Array, dtype=jnp.bfloat16) -> Params:
    """Random weights with the real tree and shapes, for fast tests on the `tiny` config."""
    shapes = expected_shapes(cfg)
    keys = jax.random.split(key, len(shapes))
    flat = {}
    for k, (name, shape) in zip(keys, sorted(shapes.items())):
        x = 0.1 * jax.random.normal(k, shape, jnp.float32)
        if name.endswith("ln1/scale") or name.endswith("ln2/scale") or name.endswith("final_ln/scale"):
            x = 1.0 + x  # LayerNorm multiplies by scale directly (RMSNorm uses 1 + scale)
        flat[name] = x.astype(dtype)
    return unflatten(flat)
