"""Thin glue around stock openpi: load a π0.5 policy and call its model directly.

openpi's public entry point is `policy.infer(obs_dict)`, which does input
transforms -> model -> output transforms. For benchmarking and fixtures we
also need to reach *inside* it: pass our own noise, change `num_steps`, and
time the model call alone. That means using two private attributes,
`policy._input_transform` and `policy._sample_actions`, deliberately. They
mirror third_party/openpi/src/openpi/policies/policy.py:68-95; if openpi
changes them, this file is the one place to update.
"""

from __future__ import annotations

import os

# Must happen before JAX starts the GPU backend: otherwise JAX reserves 75% of
# the card's memory at startup, and the 10 GB 3080 has little room to spare.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from collections.abc import Callable  # noqa: E402

import fsspec  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from openpi.models import model as _model  # noqa: E402
from openpi.policies import policy as _policy  # noqa: E402
from openpi.policies import policy_config  # noqa: E402
from openpi.shared import download  # noqa: E402
from openpi.training import config as _config  # noqa: E402

# openpi's checkpoints and tokenizer live in public Google Cloud buckets. Without
# gsutil installed, openpi downloads through gcsfs, which picks up any stale
# gcloud login on the machine and fails with "401 Invalid Credentials". Public
# buckets need no login, so connect anonymously.
for _proto in ("gs", "gcs"):
    fsspec.config.conf.setdefault(_proto, {})["token"] = "anon"

# openpi downloads its own bucket with gsutil whenever gsutil is installed. Colab has
# gsutil but not its compiled crcmod module, and then gsutil refuses the checkpoints'
# large multi-part files ("requires integrity checking with CRC32c"). Always use the
# anonymous gcsfs path above instead: it works on every machine and keeps downloads
# identical between the desktop and Colab.
download._download_gsutil = download._download_fsspec


_original_restore_params = _model.restore_params


def _restore_params_via_host(params_path, *, dtype=None, **_ignored):
    """Load weights into CPU memory, cast to `dtype` there, then move them to the GPU.

    The checkpoint stores float32 (4 bytes per weight). openpi's default loads each
    float32 array onto the GPU and casts it to bf16 there. On the 10 GB 3080 that
    briefly needs more than JAX's 7.75 GB cap, and it leaves JAX's memory pool
    swollen, starving cuDNN of scratch space. Casting on the CPU means the GPU only
    ever holds the bf16 weights (~6.2 GB). The values are identical either way.
    """
    params = _original_restore_params(params_path, restore_type=np.ndarray, dtype=dtype)
    return jax.device_put(params)


def load_policy(config_name: str) -> _policy.Policy:
    """Download (first time only, cached in ~/.cache/openpi) and load a trained policy.

    Uses openpi's own `create_trained_policy` unchanged, except that its weight-loading
    call is swapped for `_restore_params_via_host` while the policy is being built.
    """
    checkpoint_dir = download.maybe_download(f"gs://openpi-assets/checkpoints/{config_name}")
    _model.restore_params = _restore_params_via_host
    try:
        return policy_config.create_trained_policy(_config.get_config(config_name), checkpoint_dir)
    finally:
        _model.restore_params = _original_restore_params


def prepare_observation(policy: _policy.Policy, obs: dict) -> _model.Observation:
    """Same steps as Policy.infer up to the model call: transforms, then add a batch dim of 1."""
    inputs = policy._input_transform(jax.tree.map(lambda x: x, obs))
    # Batch size 1: every array gets a leading axis of length 1.
    inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
    return _model.Observation.from_dict(inputs)


def model_space_actions(
    policy: _policy.Policy, obs: dict, noise: np.ndarray, num_steps: int = 10
) -> np.ndarray:
    """The model's raw output (action_horizon, 32): before un-normalizing and slicing to the robot."""
    observation = prepare_observation(policy, obs)
    out = policy._sample_actions(
        jax.random.key(0), observation, noise=jnp.asarray(noise)[None], num_steps=num_steps
    )
    return np.asarray(jax.block_until_ready(out))[0].astype(np.float32)


def make_device_call(
    policy: _policy.Policy, obs: dict, noise: np.ndarray, num_steps: int
) -> Callable[[], jax.Array]:
    """The 'device view' from spec §6: inputs are prepared and moved to the device *once*,
    so each call times only the compiled model, not Python transforms or host->device copies."""
    observation = jax.device_put(prepare_observation(policy, obs))
    noise_dev = jax.device_put(jnp.asarray(noise)[None])
    rng = jax.random.key(0)

    def call() -> jax.Array:
        return policy._sample_actions(rng, observation, noise=noise_dev, num_steps=num_steps)

    return call


def peak_memory_bytes() -> int | None:
    """Most device memory in use at any point so far (None if the backend doesn't report it)."""
    stats = jax.devices()[0].memory_stats()
    return None if stats is None else stats.get("peak_bytes_in_use")
