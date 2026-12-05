"""One π0.5 inference on random inputs: does it run, what shapes come out, how much memory?

Run: uv run --project third_party/openpi python reference/smoke_openpi.py --config pi05_libero
"""

from __future__ import annotations

import argparse

import openpi_runner  # first: sets XLA_PYTHON_CLIENT_PREALLOCATE before JAX starts
from fixtures import make_noise
from openpi.policies import droid_policy, libero_policy

_EXAMPLES = {"pi05_libero": libero_policy.make_libero_example, "pi05_droid": droid_policy.make_droid_example}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="pi05_libero", choices=sorted(_EXAMPLES))
    args = p.parse_args(argv)

    policy = openpi_runner.load_policy(args.config)
    obs = _EXAMPLES[args.config]()
    out = policy.infer(obs)  # first call includes compilation (slow)
    horizon = out["actions"].shape[0]
    model_actions = openpi_runner.model_space_actions(policy, obs, make_noise(0, horizon))
    peak = openpi_runner.peak_memory_bytes()

    print(f"output actions shape (after transforms): {out['actions'].shape}")
    print(f"model-space actions shape:               {model_actions.shape}")
    print(f"peak device memory: {peak / 1024**3:.2f} GB" if peak else "peak device memory: n/a")
    print(f"openpi policy_timing.infer_ms (first call, incl. compile): {out['policy_timing']['infer_ms']:.1f}")


if __name__ == "__main__":
    main()
