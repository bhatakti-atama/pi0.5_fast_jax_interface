"""Golden fixtures: saved inputs + fixed noise + openpi's outputs.

Every later correctness check compares against these. Two design points:
- The noise is saved with each fixture. Flow matching starts from random noise
  (primer §1.4), so different noise gives different actions, and comparing
  outputs made from different noise would be meaningless.
- Inputs are saved *raw* (exactly what `policy.infer` receives), so the engine
  can later be tested on its own preprocessing too.

On disk: <dir>/meta.json (includes the ordered id list) + one <id>.npz per fixture.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_OBS_PREFIX = "obs::"


@dataclass
class Fixture:
    id: str
    obs: dict[str, np.ndarray | str]
    noise: np.ndarray  # float32 (action_horizon, 32)
    model_actions: np.ndarray | None = None  # sample_actions output, before output transforms
    actions: np.ndarray | None = None  # after output transforms (what the robot gets)


def make_noise(seed: int, action_horizon: int, action_dim: int = 32) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((action_horizon, action_dim)).astype(np.float32)


def save_fixtures(directory: Path, fixtures: list[Fixture], meta: dict) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for f in fixtures:
        arrays: dict[str, np.ndarray] = {"noise": f.noise}
        for k, v in f.obs.items():
            # Strings become unicode numpy arrays (no pickling needed); restored with str() on load.
            arrays[_OBS_PREFIX + k] = np.array(v) if isinstance(v, str) else np.asarray(v)
        if f.model_actions is not None:
            arrays["model_actions"] = f.model_actions
        if f.actions is not None:
            arrays["actions"] = f.actions
        np.savez(directory / f"{f.id}.npz", **arrays)
    (directory / "meta.json").write_text(json.dumps({**meta, "ids": [f.id for f in fixtures]}, indent=2))


def load_fixtures(directory: Path) -> tuple[list[Fixture], dict]:
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text())
    fixtures = []
    for fid in meta["ids"]:
        with np.load(directory / f"{fid}.npz", allow_pickle=False) as z:
            obs: dict[str, np.ndarray | str] = {}
            for key in z.files:
                if key.startswith(_OBS_PREFIX):
                    v = z[key]
                    obs[key[len(_OBS_PREFIX):]] = str(v) if v.dtype.kind == "U" else v
            fixtures.append(
                Fixture(
                    id=fid,
                    obs=obs,
                    noise=z["noise"],
                    model_actions=z["model_actions"] if "model_actions" in z.files else None,
                    actions=z["actions"] if "actions" in z.files else None,
                )
            )
    return fixtures, meta


def model_actions_by_id(fixtures: list[Fixture]) -> dict[str, np.ndarray]:
    missing = [f.id for f in fixtures if f.model_actions is None]
    if missing:
        raise ValueError(f"fixtures without model_actions: {missing}")
    return {f.id: f.model_actions for f in fixtures}
