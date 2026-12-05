"""Build golden fixtures: real LIBERO frames + fixed noise + stock openpi's outputs.

Run:
  uv run --project third_party/openpi python reference/make_fixtures.py --config pi05_libero --device-label gpu
Writes results/fixtures/<config>/<device-slug>/ (meta.json + f00.npz .. f31.npz).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import openpi_runner  # first: sets XLA_PYTHON_CLIENT_PREALLOCATE before JAX starts
from benchlib import collect_metadata, device_slug
from fixtures import Fixture, make_noise, save_fixtures
from frames import libero_frames, to_droid_obs

_ACTION_HORIZON = {"pi05_libero": 10, "pi05_droid": 15}
_EPISODES = (0, 1, 2, 3)


def main(argv: list[str] | None = None, results_root: Path = Path("results")) -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, choices=sorted(_ACTION_HORIZON))
    p.add_argument("--device-label", required=True, help="e.g. gpu or tpu; becomes the folder name")
    p.add_argument("--n", type=int, default=32)
    args = p.parse_args(argv)

    frames = libero_frames(n=args.n, episodes=_EPISODES)
    if args.config == "pi05_droid":
        frames = [to_droid_obs(f) for f in frames]

    policy = openpi_runner.load_policy(args.config)
    horizon = _ACTION_HORIZON[args.config]
    fixtures = []
    for i, obs in enumerate(frames):
        noise = make_noise(i, horizon)  # seed = fixture index, so every device uses the same noise
        model_actions = openpi_runner.model_space_actions(policy, obs, noise)
        actions = policy.infer(obs, noise=noise)["actions"]
        fixtures.append(Fixture(id=f"f{i:02d}", obs=obs, noise=noise, model_actions=model_actions, actions=actions))
        print(f"{fixtures[-1].id}: prompt={obs['prompt']!r}")

    out_dir = results_root / "fixtures" / args.config / device_slug(args.device_label)
    meta = {**collect_metadata(args.config, "fixtures"), "n": args.n, "episodes": list(_EPISODES)}
    save_fixtures(out_dir, fixtures, meta)
    print(f"wrote {len(fixtures)} fixtures to {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
