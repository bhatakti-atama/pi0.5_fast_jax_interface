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
from models.pi05.preprocess import Preprocessor, load_preprocessor
from models.pi05.weights import Params, load_params
from parity_data import ModelInputs


class Pi05Engine:
    def __init__(self, cfg: Pi05Config, params: Params, preprocessor: Preprocessor):
        self.cfg = cfg
        self.params = params
        self.preprocessor = preprocessor
        self._fns: dict[int, Callable] = {}  # one compiled program per num_steps

    @classmethod
    def load(cls, config_name: str) -> Pi05Engine:
        cfg = get_config(config_name)
        params = load_params(assets.checkpoint_dir(config_name) / "params", cfg)
        return cls(cfg, params, load_preprocessor(cfg))

    def _fn(self, num_steps: int) -> Callable:
        # jit compiles on the first call for each new set of input shapes; num_steps changes the
        # program itself (the loop's step size), so each value gets its own jitted function.
        if num_steps not in self._fns:
            self._fns[num_steps] = model.make_sample_fn(self.cfg, num_steps)
        return self._fns[num_steps]

    def device_call(self, inp: ModelInputs, noise: np.ndarray, num_steps: int = 10) -> Callable[[], jax.Array]:
        """A zero-argument call over inputs already on the device (same contract as openpi_runner.make_device_call)."""
        inputs = jax.device_put(model.inputs_from_numpy(inp))
        noise_dev = jax.device_put(jnp.asarray(noise, jnp.float32)[None])
        fn = self._fn(num_steps)
        params = self.params

        def call() -> jax.Array:
            return fn(params, inputs, noise_dev)

        return call

    def model_actions(self, inp: ModelInputs, noise: np.ndarray, num_steps: int = 10) -> np.ndarray:
        """[H, 32] float32 model-space actions (before un-normalizing)."""
        out = self._fn(num_steps)(self.params, model.inputs_from_numpy(inp), jnp.asarray(noise, jnp.float32)[None])
        return np.asarray(jax.device_get(out))[0].astype(np.float32)

    def infer(self, raw_obs: dict, noise: np.ndarray) -> np.ndarray:
        """End to end: raw observation → robot actions [H, robot_action_dim]."""
        return self.preprocessor.outputs(self.model_actions(self.preprocessor.inputs(raw_obs), noise))
