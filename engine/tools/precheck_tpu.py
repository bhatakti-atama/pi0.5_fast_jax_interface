"""Compile-check the real π0.5 program for a TPU, on any machine, without weights or a TPU.

`jax.jit(f).trace(*shapes).lower(lowering_platforms=("tpu",))` runs JAX's lowering for a
TPU target from shapes and dtypes alone (`ShapeDtypeStruct`), so a shape or dtype mistake
in the full-size model shows up locally in seconds instead of on Colab (same idea as
lab/common/tpu_lower.py). What it can't catch: TPU memory limits and errors from the final
XLA compile on the chip.

Run from engine/:  uv run python -m tools.precheck_tpu
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from models.pi05 import model
from models.pi05.config import get_config
from models.pi05.options import get_options
from models.pi05.weights import expected_shapes, unflatten

CONFIGS = ("pi05_libero", "pi05_droid")


def lower_config(name: str, num_steps: int, variant: str = "e2", tokens: int | None = None) -> str:
    """Lower one program for a TPU. `tokens` is the prompt length (an E3 bucket); default max_token_len."""
    cfg = get_config(name)
    spec = jax.ShapeDtypeStruct
    params = unflatten({k: spec(s, jnp.bfloat16) for k, s in expected_shapes(cfg).items()})
    n, t = cfg.siglip.image_size, tokens or cfg.max_token_len
    inputs = model.Inputs(
        images=spec((1, cfg.num_slots, n, n, 3), jnp.float32),
        image_masks=spec((1, cfg.num_slots), jnp.bool_),
        tokens=spec((1, t), jnp.int32),
        token_mask=spec((1, t), jnp.bool_),
        state=spec((1, cfg.action_dim), jnp.float32),
    )
    noise = spec((1, cfg.action_horizon, cfg.action_dim), jnp.float32)
    fn = model.make_sample_fn(cfg, num_steps, get_options(variant))
    return fn.trace(params, inputs, noise).lower(lowering_platforms=("tpu",)).as_text()


def main() -> None:
    for name in CONFIGS:
        for variant in ("e0", "e2"):
            for steps in (1, 10):
                lower_config(name, steps, variant)
                print(f"OK  {name} {variant} num_steps={steps}")
        # E3 runs one program per prompt bucket: lower each.
        for b in get_config(name).token_buckets:
            lower_config(name, 10, "e3", tokens=b)
            print(f"OK  {name} e3 bucket={b} num_steps=10")


if __name__ == "__main__":
    main()
