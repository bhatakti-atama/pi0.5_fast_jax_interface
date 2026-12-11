"""The engine's public face: load once, then call it per observation.

Two ways in, matching the two benchmark views (spec §6):
- `infer(raw_obs, noise)`: end-to-end, numpy in → numpy robot actions out (what a robot calls);
- `device_call(...)`: inputs placed on the device once, so a timer around the returned
  function sees only the compiled model (what the device-view benchmark times).
"""

from __future__ import annotations

import time
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from models.pi05 import assets, model
from models.pi05.buckets import pick_bucket, real_length, trim_to_bucket
from models.pi05.config import Pi05Config, get_config
from models.pi05.options import VARIANTS, EngineOptions
from models.pi05.preprocess import Preprocessor, load_preprocessor
from models.pi05.weights import Params, load_params
from parity_data import ModelInputs


SLOT_NAMES = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")  # openpi's camera slot keys, in order


class Pi05Engine:
    def __init__(self, cfg: Pi05Config, params: Params, preprocessor: Preprocessor,
                 options: EngineOptions = VARIANTS["e9"]):
        self.cfg = cfg
        self.params = params
        self.preprocessor = preprocessor
        self.options = options
        self._fns: dict[int, Callable] = {}  # one compiled program per num_steps, for these options
        # E9: one adaRMS table per num_steps (~0.23 MB per step on the real configs), on the device.
        # Per engine, not shared: with_options gives a fresh engine, and a non-E9 one never builds any.
        self._tables: dict[int, model.AdaRMSTable] = {}

    @classmethod
    def load(cls, config_name: str, options: EngineOptions = VARIANTS["e9"]) -> Pi05Engine:
        """Load weights and preprocessing. Doesn't compile anything: call `warmup()` once at startup,
        or the first request in each prompt bucket pays a compile (seconds on a TPU)."""
        cfg = get_config(config_name)
        params = load_params(assets.checkpoint_dir(config_name) / "params", cfg)
        return cls(cfg, params, load_preprocessor(cfg), options)

    def with_options(self, options: EngineOptions) -> Pi05Engine:
        """The same weights and preprocessing under other options (a separate compiled program).

        Options change the program, never the weights, so no copy is made: the sweep uses this
        to compare variants in one process with one checkpoint load.
        """
        return Pi05Engine(self.cfg, self.params, self.preprocessor, options)

    def _check_inputs(self, inp: ModelInputs) -> None:
        """Refuse inputs that mark a config-absent slot present, rather than dropping that image.

        Checked here, on the host, because a compiled program can't raise. Costs a few
        microseconds on a 3-element numpy array.
        """
        if not self.options.skip_absent_slots:
            return
        masks = np.asarray(inp.image_masks).reshape(-1, self.cfg.num_slots)
        for i in range(self.cfg.num_slots):
            if i not in self.cfg.present_slots and masks[:, i].any():
                raise ValueError(
                    f"slot {i} ({SLOT_NAMES[i]}) is marked present in the inputs, but config {self.cfg.name!r} "
                    f"lists only slots {self.cfg.present_slots} as present, and options skip absent slots. "
                    f"Use a config whose present_slots include it, or options with skip_absent_slots=False."
                )

    def bucket_for(self, inp: ModelInputs) -> int | None:
        """The prompt length this request runs at (E3), or None when options don't bucket prompts."""
        if not self.options.prompt_buckets:
            return None
        return pick_bucket(real_length(inp.token_mask), self.cfg.token_buckets)

    def _prepare(self, inp: ModelInputs, bucket: int | None = None) -> ModelInputs:
        """Host-side checks and E3's trim, run before every call.

        E3 cuts the prompt's trailing padding down to a bucket here, on the host, so the device
        never sees a padding token past the bucket. The bucket is a Python int, so each bucket is a
        fixed input shape and jit keeps one compiled program per bucket (see warmup).
        `bucket` forces a larger bucket than needed; the benchmark uses it to time every bucket.
        """
        self._check_inputs(inp)
        if not self.options.prompt_buckets:
            if bucket is not None:
                raise ValueError("a bucket was given, but these options don't use prompt buckets (prompt_buckets=False)")
            return inp
        if bucket is None:
            bucket = self.bucket_for(inp)
        elif bucket not in self.cfg.token_buckets:
            raise ValueError(f"bucket {bucket} is not one of config {self.cfg.name!r}'s token_buckets {self.cfg.token_buckets}")
        return trim_to_bucket(inp, bucket)

    def warmup(self, num_steps: tuple[int, ...] = (10,)) -> float:
        """Compile (and run once) every program a request can need; returns the elapsed ms.

        With E9 this also builds the adaRMS table for each step count (device_call builds it), so
        no request waits on a table either.

        With prompt buckets that's one program per bucket per step count, otherwise the single
        full-length shape. jit keys its cache on input shapes and dtypes, not values, so dummy
        inputs with real shapes and dtypes build exactly the programs real requests reuse:
        afterwards no request waits on a compile, whichever bucket it lands in.
        """
        cfg = self.cfg
        n = cfg.max_token_len
        dummy = ModelInputs(
            images=np.zeros((cfg.num_slots, cfg.siglip.image_size, cfg.siglip.image_size, 3), np.float32),
            image_masks=np.array([i in cfg.present_slots for i in range(cfg.num_slots)]),
            tokens=np.zeros(n, np.int32),
            token_mask=np.arange(n) < 1,  # 1 real token (BOS); _prepare(bucket=b) sets the shape
            state=np.zeros(cfg.action_dim, np.float32),
        )
        noise = np.zeros((cfg.action_horizon, cfg.action_dim), np.float32)
        buckets = cfg.token_buckets if self.options.prompt_buckets else (None,)
        t0 = time.perf_counter()
        for steps in num_steps:
            for b in buckets:
                self.device_call(dummy, noise, num_steps=steps, bucket=b)().block_until_ready()
        return (time.perf_counter() - t0) * 1e3

    def _fn(self, num_steps: int) -> Callable:
        # jit compiles on the first call for each new set of input shapes (so once per E3 bucket);
        # num_steps changes the program itself (the loop's step size), so each value gets its own
        # jitted function.
        if num_steps not in self._fns:
            self._fns[num_steps] = model.make_sample_fn(self.cfg, num_steps, self.options)
        return self._fns[num_steps]

    def _table(self, num_steps: int) -> model.AdaRMSTable | None:
        """E9's adaRMS table for this step count, built once on first use; None without E9.

        Built by its own small jitted program from the params already on the device, so it
        costs one pass over the adaRMS kernels per step count, instead of one per denoising step.
        """
        if not self.options.precompute_adarms:
            return None
        if num_steps not in self._tables:
            self._tables[num_steps] = model.make_adarms_table_fn(self.cfg, num_steps)(self.params)
        return self._tables[num_steps]

    def device_call(self, inp: ModelInputs, noise: np.ndarray, num_steps: int = 10,
                    bucket: int | None = None) -> Callable[[], jax.Array]:
        """A zero-argument call over inputs already on the device (same contract as openpi_runner.make_device_call).

        `bucket` (E3 only) forces a prompt length bucket instead of the smallest that fits.
        """
        inp = self._prepare(inp, bucket)
        inputs = jax.device_put(model.inputs_from_numpy(inp))
        noise_dev = jax.device_put(jnp.asarray(noise, jnp.float32)[None])
        fn = self._fn(num_steps)
        params = self.params
        table = self._table(num_steps)

        def call() -> jax.Array:
            return fn(params, inputs, noise_dev, table)

        return call

    def model_actions(self, inp: ModelInputs, noise: np.ndarray, num_steps: int = 10) -> np.ndarray:
        """[H, 32] float32 model-space actions (before un-normalizing)."""
        inp = self._prepare(inp)
        out = self._fn(num_steps)(self.params, model.inputs_from_numpy(inp), jnp.asarray(noise, jnp.float32)[None],
                                  self._table(num_steps))
        return np.asarray(jax.device_get(out))[0].astype(np.float32)

    def infer(self, raw_obs: dict, noise: np.ndarray) -> np.ndarray:
        """End to end: raw observation → robot actions [H, robot_action_dim]."""
        return self.preprocessor.outputs(self.model_actions(self.preprocessor.inputs(raw_obs), noise))
