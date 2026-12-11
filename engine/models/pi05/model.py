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
from models.pi05.options import E0, EngineOptions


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


def embed_prefix(params: dict, cfg: Pi05Config, inp: Inputs, opts: EngineOptions = E0):
    """Image tokens for each camera slot, then the prompt's token embeddings.

    Returns (tokens bf16 [B, S, 2048], input_mask bool [B, S], ar_mask bool [S]).

    With `opts.skip_absent_slots` (E2, bottleneck B1), slots outside `cfg.present_slots`
    are left out entirely. That's lossless because, in E0, such a slot is a zero image with
    mask False: its tokens are invalid as attention keys (softmax weight exactly 0), they add
    0 to the position count (`cumsum(input_mask)`), and the suffix never reads them. Removing
    them changes matmul shapes, not the math. The choice is a static Python tuple, so the
    compiled program contains no work for the absent slot at all.

    A present slot whose mask is False for one request (a camera dropout) is still encoded
    and masked, exactly as in E0.
    """
    slots = tuple(cfg.present_slots) if opts.skip_absent_slots else tuple(range(cfg.num_slots))
    p = cfg.siglip.num_patches
    if opts.siglip_batched:
        # One SigLIP call for all slots: [B, L, H, W, 3] → [B*L, H, W, 3] → [B*L, 256, D]
        # → [B, L*256, D]. The reshape keeps slot-major order, the same order as concatenating
        # per-slot outputs. SigLIP's weights are read once instead of once per slot.
        imgs = inp.images[:, slots]
        b, n_slots = imgs.shape[:2]
        flat = siglip.encode_image(params["siglip"], cfg.siglip, imgs.reshape(b * n_slots, *imgs.shape[2:]))
        image_tokens = [flat.reshape(b, n_slots * p, flat.shape[-1])]
    else:
        # One SigLIP call per slot, like openpi (E0 fidelity).
        image_tokens = [siglip.encode_image(params["siglip"], cfg.siglip, inp.images[:, s]) for s in slots]
    image_mask = jnp.repeat(inp.image_masks[:, slots], p, axis=1)  # each slot's mask over its 256 tokens
    # Text: look up each token's embedding row, scaled by sqrt(width) (Gemma's convention).
    emb = params["embed"][inp.tokens]
    emb = emb * jnp.sqrt(cfg.llm.width).astype(emb.dtype)
    tokens = jnp.concatenate([*image_tokens, emb.astype(jnp.bfloat16)], axis=1)
    input_mask = jnp.concatenate([image_mask, inp.token_mask], axis=1)
    ar_mask = jnp.zeros((tokens.shape[1],), jnp.bool_)  # full attention among images and text
    return tokens, input_mask, ar_mask


def compute_prefix(params: dict, cfg: Pi05Config, inp: Inputs, opts: EngineOptions = E0):
    """The prefix pass: returns (kv_cache, prefix_mask). Runs once per inference."""
    tokens, input_mask, ar_mask = embed_prefix(params, cfg, inp, opts)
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


def time_cond(params: dict, cfg: Pi05Config, t: jax.Array) -> jax.Array:
    """Time t [B] → the adaRMS conditioning `cond` [B, W] float32 (sin-cos embedding, then the time MLP).

    Only t goes in: not the images, the prompt or the noisy actions. That's why E9 can
    precompute everything downstream of it (model.adarms_table).
    """
    t_emb = posemb_sincos(t, cfg.expert.width, min_period=4e-3, max_period=4.0)
    t_emb = jax.nn.silu(_linear(t_emb, params["time_mlp_in"]))  # nnx.swish = silu
    return jax.nn.silu(_linear(t_emb, params["time_mlp_out"]))


def embed_suffix(params: dict, cfg: Pi05Config, x_t: jax.Array, t: jax.Array):
    """Action tokens and the time conditioning for one denoising step.

    x_t: [B, H, 32] float32 noisy actions; t: [B] time (1 = pure noise, 0 = clean actions).
    Returns (tokens [B, H, W] float32, input_mask [B, H], ar_mask [H], adarms_cond [B, W] float32).
    In π0.5 the time doesn't get mixed into the tokens; it goes to every adaRMS norm instead.
    """
    tokens = _linear(x_t, params["action_in"])  # f32: x_t is f32
    cond = time_cond(params, cfg, t)
    input_mask = jnp.ones(tokens.shape[:2], jnp.bool_)
    # The first action token starts a new attention block: the prefix can't see the actions.
    ar_mask = jnp.array([True] + [False] * (cfg.action_horizon - 1))
    return tokens, input_mask, ar_mask, cond


def velocity(params: dict, cfg: Pi05Config, kv_cache, prefix_mask: jax.Array, x_t: jax.Array, time: jax.Array,
             modulation: tuple[jax.Array, jax.Array] | None = None):
    """The action expert's predicted velocity v(x_t, t): which way to move the noisy actions.

    `modulation` (E9): this step's rows of the adaRMS table; the time MLP and the adaRMS
    kernels are then not needed (cond is computed but unused, so XLA drops it).
    """
    b = x_t.shape[0]
    tokens, suffix_mask, suffix_ar_mask, cond = embed_suffix(params, cfg, x_t, jnp.broadcast_to(time, (b,)))
    suffix_attn = gemma.make_attn_mask(suffix_mask, suffix_ar_mask)  # actions among themselves
    prefix_attn = jnp.repeat(prefix_mask[:, None, :], tokens.shape[1], axis=1)  # actions → valid prefix tokens
    mask = jnp.concatenate([prefix_attn, suffix_attn], axis=-1)  # [B, H, P + H]
    positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
    out = gemma.suffix_forward(params["expert"], cfg.expert, tokens, None if modulation is not None else cond,
                               kv_cache, mask, positions, modulation)
    return _linear(out[:, -cfg.action_horizon :], params["action_out"])  # bf16


class AdaRMSTable(NamedTuple):
    """E9: every adaRMS modulation one denoising run needs, for one step count (a JAX pytree).

    layers: bf16 [num_steps, depth, 2, 3W], index 0/1 of the `2` axis = attn_norm/mlp_norm;
    final:  bf16 [num_steps, 3W] for the final norm. Row k is for the loop's k-th time.
    """

    layers: jax.Array
    final: jax.Array


def adarms_table(params: dict, cfg: Pi05Config, num_steps: int) -> AdaRMSTable:
    """Compute the modulation each step would compute, for every step, once.

    Per step, the denoising loop reads 37 adaRMS kernels of [1024, 3072] (0.23 GB, ~0.36 ms
    on the v5e: results § "Denoising step breakdown") only to turn the time embedding into
    37 vectors of 3072 values. The time is the only input and it's fixed by num_steps, so
    the answer is the same for every request: ~2.3 MB for 10 steps, computed here instead.

    Same ops as the loop, in the same shapes: `time_cond` on a batch of 1 and
    `ada_modulation` with one layer's kernel at a time (lax.map is a loop, so each matmul is
    the plain [1, W] @ [W, 3W] the scan body does, not a batched variant that could round
    differently). The times come from `time_schedule`, which replays the loop's float32 sum.
    """
    ex = params["expert"]
    dtype = jnp.bfloat16  # the action expert's activation dtype (suffix_forward casts x to bf16)

    def one_step(t):
        cond = time_cond(params, cfg, t[None])  # [1, W] float32

        def one_layer(lp):
            return jnp.stack([gemma.ada_modulation(cond, lp[name]["kernel"], lp[name]["bias"], dtype)[0]
                              for name in ("attn_norm", "mlp_norm")])  # [2, 3W]

        layers = jax.lax.map(one_layer, {k: ex["layers"][k] for k in ("attn_norm", "mlp_norm")})
        final = gemma.ada_modulation(cond, ex["final_norm"]["kernel"], ex["final_norm"]["bias"], dtype)[0]
        return layers, final

    layers, final = jax.lax.map(one_step, jnp.asarray(time_schedule(num_steps)))
    return AdaRMSTable(layers, final)


def make_adarms_table_fn(cfg: Pi05Config, num_steps: int):
    """Jitted params → AdaRMSTable for this step count (the engine builds each table once)."""
    return jax.jit(lambda params: adarms_table(params, cfg, num_steps))


def _continue(time, dt):
    """The denoising loop's condition: keep stepping while time >= -dt/2 (openpi's float test, robust to rounding)."""
    return time >= -dt / 2


def time_schedule(num_steps: int) -> np.ndarray:
    """The exact float32 times the denoising loop visits, in order: float32 [num_steps].

    The loop's time is a float32 running sum (1.0, then + dt each step), so the values are
    not exactly 1.0, 0.9, 0.8, ...: for 10 steps the third is 0.79999995. linspace or
    1 - i/n would give slightly different times and so a slightly different table. Here we
    replay the same float32 additions and the same stop test (`_continue`) on the host.
    """
    dt32 = np.float32(-1.0 / num_steps)  # the loop's weakly typed Python dt, rounded to float32 as JAX does
    times = []
    time = np.float32(1.0)
    while bool(_continue(time, dt32)):
        times.append(time)
        time = np.float32(time + dt32)
        if len(times) > num_steps:
            break
    if len(times) != num_steps:
        raise ValueError(f"the float32 time carry runs {len(times)} steps, not num_steps={num_steps}")
    return np.array(times, np.float32)


def sample_actions(
    params: dict, cfg: Pi05Config, inp: Inputs, noise: jax.Array, *, num_steps: int, opts: EngineOptions = E0,
    adarms: AdaRMSTable | None = None,
) -> jax.Array:
    """Flow matching: start from noise at t = 1 and take `num_steps` Euler steps to t = 0 (primer §1.4).

    Returns the model's actions [B, H, 32] float32 (before un-normalizing; see preprocess.py).
    With `opts.precompute_adarms` (E9), `adarms` must be the table for this num_steps; without
    it, `adarms` is ignored.
    """
    if opts.precompute_adarms and adarms is None:
        # Never fall back to the per-step matmul silently: the caller would think it runs E9.
        raise ValueError("options have precompute_adarms=True, but no table was given: "
                         "pass the AdaRMSTable from make_adarms_table_fn(cfg, num_steps)")
    table = adarms if opts.precompute_adarms else None
    if table is not None and (table.layers.shape[0], table.final.shape[0]) != (num_steps, num_steps):
        # JAX clamps out-of-range indices instead of failing, so a shorter table would silently
        # reuse its last row for the remaining steps. Shapes are known at trace time: check here.
        raise ValueError(f"the AdaRMSTable has {table.layers.shape[0]} rows, but this program runs "
                         f"num_steps={num_steps}: build it with make_adarms_table_fn(cfg, {num_steps})")
    kv_cache, prefix_mask = compute_prefix(params, cfg, inp, opts)
    dt = -1.0 / num_steps

    def step(carry):
        x_t, time, *i = carry
        # E9: the k-th step reads row k of the table (time_schedule's k-th time is this step's time).
        mod = None if table is None else (table.layers[i[0]], table.final[i[0]])
        v_t = velocity(params, cfg, kv_cache, prefix_mask, x_t, time, mod)
        # dt * v_t stays bf16 (v_t is bf16), then adds to float32 x_t: openpi's exact rounding.
        return (x_t + dt * v_t, time + dt, *(j + 1 for j in i))

    def cond(carry):
        return _continue(carry[1], dt)

    # openpi's while_loop with a data-dependent float condition (spec §4.3 B5). The E0 trace
    # showed the loop itself costs 0.05 ms on the v5e, so it stays (E1's loop variants were dropped).
    # E9 adds a step counter to the carry to index its table; without E9 the carry (and so the
    # program) is exactly what it was before E9.
    init = (noise.astype(jnp.float32), jnp.float32(1.0)) + ((jnp.int32(0),) if table is not None else ())
    x_0 = jax.lax.while_loop(cond, step, init)[0]
    return x_0


def make_sample_fn(cfg: Pi05Config, num_steps: int, opts: EngineOptions = E0):
    """Jitted (params, inputs, noise, adarms=None) → actions, with num_steps and the options fixed at trace time.

    The E9 table is an argument, not a constant baked into the program: like the params, it's
    data, so the compiled program (and the compile cache) stays independent of the weights.
    """
    return jax.jit(lambda params, inp, noise, adarms=None: sample_actions(
        params, cfg, inp, noise, num_steps=num_steps, opts=opts, adarms=adarms))
