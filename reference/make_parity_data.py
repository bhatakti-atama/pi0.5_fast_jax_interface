"""Save openpi's model inputs and intermediate activations, for checking the engine.

Run (openpi env, CPU, slow: about one openpi forward pass per fixture plus a few more):
  JAX_PLATFORMS=cpu uv run --project third_party/openpi python reference/make_parity_data.py --config pi05_libero

Reads the fixture inputs from results/fixtures/<config>/tpu (so ids, frames and
noise match the Colab fixtures exactly) and writes, next to it:
  model_inputs/   one ModelInputs per fixture (what the model receives after transforms)
  activations/    f00.npz, f01.npz: openpi's tensors at each stage (see parity_data.py)
  resize_case.npz (libero only) a 480x640 camera image and openpi's 224x224 model image for it

The stage tensors come from calling openpi's own sub-modules in the same order as
`Pi0.sample_actions` (third_party/openpi/src/openpi/models/pi0.py). If openpi
changes that function, this is the file to update.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import openpi_runner  # first: sets XLA_PYTHON_CLIENT_PREALLOCATE before JAX starts

import einops  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from openpi.models import model as _model  # noqa: E402
from openpi.models.pi0 import make_attn_mask  # noqa: E402
from PIL import Image  # noqa: E402

from fixtures import load_fixtures  # noqa: E402
from parity_data import ModelInputs, save_activations, save_model_inputs  # noqa: E402

SLOTS = _model.IMAGE_KEYS  # ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
ACTIVATION_IDS = ("f00", "f01")


def _f32(x) -> np.ndarray:
    return np.asarray(jnp.asarray(x, jnp.float32))


def to_model_inputs(obs: _model.Observation) -> ModelInputs:
    """openpi Observation (batch of 1) -> ModelInputs (no batch axis)."""
    return ModelInputs(
        images=np.stack([np.asarray(obs.images[k][0], np.float32) for k in SLOTS]),
        image_masks=np.array([bool(obs.image_masks[k][0]) for k in SLOTS]),
        tokens=np.asarray(obs.tokenized_prompt[0], np.int32),
        token_mask=np.asarray(obs.tokenized_prompt_mask[0], np.bool_),
        state=np.asarray(obs.state[0], np.float32),
    )


def activations(policy, raw_obs: dict, noise: np.ndarray) -> dict[str, np.ndarray]:
    """openpi's tensors at each stage of the first denoising step, for one fixture."""
    model = policy._model
    obs = _model.preprocess_observation(None, openpi_runner.prepare_observation(policy, raw_obs), train=False)
    x_t = jnp.asarray(noise)[None]
    horizon = x_t.shape[1]

    img_tokens = [model.PaliGemma.img(obs.images[k], train=False)[0][0] for k in SLOTS]

    # Prefix: same steps as sample_actions before the loop.
    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(obs)
    prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = model.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

    # One suffix step at time = 1.0, copied from sample_actions.step.
    time = jnp.ones((1,), jnp.float32)
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(obs, x_t, time)
    suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
    prefix_to_suffix = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
    full_mask = jnp.concatenate([prefix_to_suffix, suffix_attn_mask], axis=-1)
    suffix_positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
    (_, suffix_out), _ = model.PaliGemma.llm(
        [None, suffix_tokens], mask=full_mask, positions=suffix_positions,
        kv_cache=kv_cache, adarms_cond=[None, adarms_cond],
    )
    v_t = model.action_out_proj(suffix_out[:, -horizon:])

    k, v = kv_cache  # each (layers, batch, tokens, kv_heads, head_dim)
    return {
        "img_tokens": np.stack([_f32(t) for t in img_tokens]),
        "prefix_tokens": _f32(prefix_tokens[0]),
        "prefix_mask": np.asarray(prefix_mask[0], np.bool_),
        "prefix_ar_mask": np.asarray(prefix_ar_mask, np.bool_),
        "kv_k": _f32(k[:, 0]),
        "kv_v": _f32(v[:, 0]),
        "suffix_tokens_t1": _f32(suffix_tokens[0]),
        "adarms_cond_t1": _f32(adarms_cond[0]),
        "v_t1": _f32(v_t[0]),
        "actions_1step": openpi_runner.model_space_actions(policy, raw_obs, noise, num_steps=1),
    }


def resize_case(policy, raw_obs: dict) -> dict[str, np.ndarray]:
    """A non-224 camera image (480x640, like a real robot camera) and openpi's model image for it."""
    big = np.asarray(Image.fromarray(raw_obs["observation/image"]).resize((640, 480), Image.BILINEAR))
    obs = openpi_runner.prepare_observation(policy, {**raw_obs, "observation/image": big})
    return {"raw": big, "model": np.asarray(obs.images["base_0_rgb"][0], np.float32)}


def main(argv: list[str] | None = None, results_root: Path = Path("results")) -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, choices=["pi05_libero", "pi05_droid"])
    args = p.parse_args(argv)

    root = results_root / "fixtures" / args.config
    fixtures, _ = load_fixtures(root / "tpu")
    policy = openpi_runner.load_policy(args.config)

    inputs = {f.id: to_model_inputs(openpi_runner.prepare_observation(policy, f.obs)) for f in fixtures}
    save_model_inputs(root / "model_inputs", inputs)
    print(f"wrote {len(inputs)} model inputs")

    by_id = {f.id: f for f in fixtures}
    for fid in ACTIVATION_IDS:
        save_activations(root / "activations" / f"{fid}.npz", activations(policy, by_id[fid].obs, by_id[fid].noise))
        print(f"wrote activations for {fid}")

    if args.config == "pi05_libero":
        np.savez(root / "resize_case.npz", **resize_case(policy, fixtures[0].obs))
        print("wrote resize_case.npz")
    return root


if __name__ == "__main__":
    main()
