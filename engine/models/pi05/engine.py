"""The engine's public face: load once, then call it per observation.

Two ways in, matching the two benchmark views (spec §6):
- `infer(raw_obs, noise)`: end-to-end, numpy in → numpy robot actions out (what a robot calls);
- `device_call(...)`: inputs placed on the device once, so a timer around the returned
  function sees only the compiled model (what the device-view benchmark times).
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from models.pi05 import assets, model
from models.pi05.config import Pi05Config, get_config
from models.pi05.options import VARIANTS, EngineOptions
from models.pi05.preprocess import Preprocessor, load_preprocessor
from models.pi05.weights import Params, load_params
from parity_data import ModelInputs


SLOT_NAMES = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")  # openpi's camera slot keys, in order


class Pi05Engine:
    def __init__(self, cfg: Pi05Config, params: Params, preprocessor: Preprocessor,
                 options: EngineOptions = VARIANTS["e2"]):
        self.cfg = cfg
        self.params = params
        self.preprocessor = preprocessor
        self.options = options
        self._fns: dict[int, Callable] = {}  # one compiled program per num_steps, for these options

    @classmethod
    def load(cls, config_name: str, options: EngineOptions = VARIANTS["e2"]) -> Pi05Engine:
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

    def _fn(self, num_steps: int) -> Callable:
        # jit compiles on the first call for each new set of input shapes; num_steps changes the
        # program itself (the loop's step size), so each value gets its own jitted function.
        if num_steps not in self._fns:
            self._fns[num_steps] = model.make_sample_fn(self.cfg, num_steps, self.options)
        return self._fns[num_steps]

    def device_call(self, inp: ModelInputs, noise: np.ndarray, num_steps: int = 10) -> Callable[[], jax.Array]:
        """A zero-argument call over inputs already on the device (same contract as openpi_runner.make_device_call)."""
        self._check_inputs(inp)
        inputs = jax.device_put(model.inputs_from_numpy(inp))
        noise_dev = jax.device_put(jnp.asarray(noise, jnp.float32)[None])
        fn = self._fn(num_steps)
        params = self.params

        def call() -> jax.Array:
            return fn(params, inputs, noise_dev)

        return call

    def model_actions(self, inp: ModelInputs, noise: np.ndarray, num_steps: int = 10) -> np.ndarray:
        """[H, 32] float32 model-space actions (before un-normalizing)."""
        self._check_inputs(inp)
        out = self._fn(num_steps)(self.params, model.inputs_from_numpy(inp), jnp.asarray(noise, jnp.float32)[None])
        return np.asarray(jax.device_get(out))[0].astype(np.float32)

    def infer(self, raw_obs: dict, noise: np.ndarray) -> np.ndarray:
        """End to end: raw observation → robot actions [H, robot_action_dim]."""
        return self.preprocessor.outputs(self.model_actions(self.preprocessor.inputs(raw_obs), noise))
