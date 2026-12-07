"""Data for checking the engine against openpi, in plain numpy (no openpi, no JAX).

Phase 1's fixtures hold *raw* observations and openpi's final actions. To find
where an engine bug lives, we also need what sits in between:

- **Model inputs**: the arrays openpi's model actually receives, after its host-side
  transforms (tokenized prompt, normalized state, images scaled to [-1, 1]). With
  these, the engine's model can be tested apart from its preprocessing, and the
  preprocessing can be tested apart from the model.
- **Activations**: openpi's intermediate tensors for a couple of fixtures (image
  tokens, KV cache, first velocity, ...). When the final actions disagree, these
  say which stage went wrong first.

Written by `make_parity_data.py` (openpi env), read by the engine's tests (engine env).
Both environments import this file, which is why it may only use numpy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

NUM_SLOTS = 3  # camera slots: base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb
IMAGE_SIZE = 224
MAX_TOKEN_LEN = 200
ACTION_DIM = 32


@dataclass
class ModelInputs:
    """One observation as openpi's model sees it, without the batch axis."""

    images: np.ndarray  # float32 (3, 224, 224, 3), values in [-1, 1], slot order above
    image_masks: np.ndarray  # bool (3,): False = blank slot
    tokens: np.ndarray  # int32 (200,): tokenized prompt, padded with 0
    token_mask: np.ndarray  # bool (200,): True for real tokens
    state: np.ndarray  # float32 (32,): normalized, zero-padded robot state


_SPEC = {
    "images": ((NUM_SLOTS, IMAGE_SIZE, IMAGE_SIZE, 3), np.float32),
    "image_masks": ((NUM_SLOTS,), np.bool_),
    "tokens": ((MAX_TOKEN_LEN,), np.int32),
    "token_mask": ((MAX_TOKEN_LEN,), np.bool_),
    "state": ((ACTION_DIM,), np.float32),
}


def _check(fid: str, mi: ModelInputs) -> None:
    for name, (shape, dtype) in _SPEC.items():
        a = getattr(mi, name)
        if a.shape != shape or a.dtype != dtype:
            raise ValueError(f"{fid}: {name} has shape {a.shape} dtype {a.dtype}, expected {shape} {np.dtype(dtype)}")


def save_model_inputs(directory: Path, inputs: dict[str, ModelInputs]) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for fid, mi in inputs.items():
        np.savez(directory / f"{fid}.npz", **{f.name: getattr(mi, f.name) for f in fields(ModelInputs)})
    (directory / "meta.json").write_text(json.dumps({"ids": list(inputs)}, indent=2))


def load_model_inputs(directory: Path) -> dict[str, ModelInputs]:
    """Load and validate. A wrong shape or dtype raises ValueError naming the field."""
    directory = Path(directory)
    ids = json.loads((directory / "meta.json").read_text())["ids"]
    out = {}
    for fid in ids:
        with np.load(directory / f"{fid}.npz", allow_pickle=False) as z:
            mi = ModelInputs(**{f.name: z[f.name] for f in fields(ModelInputs)})
        _check(fid, mi)
        out[fid] = mi
    return out


def save_activations(path: Path, acts: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **acts)


def load_activations(path: Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
