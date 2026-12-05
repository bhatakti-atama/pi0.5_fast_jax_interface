"""Real camera frames for fixtures, taken from the public LIBERO dataset.

Random-noise images are far from what the model was trained on and could
hide numerical problems that only show up on real scenes, so fixtures use
real frames. Only a few episodes are downloaded (cached by LeRobot under
~/.cache/huggingface/lerobot).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from openpi_client import image_tools

LIBERO_REPO_ID = "physical-intelligence/libero"


IMAGE_SIZE = 224


def _to_uint8_hwc(img) -> np.ndarray:
    """LeRobot returns images as float CHW in [0, 1] (torch tensors); policies take uint8 HWC.

    The dataset stores 256x256 frames. openpi's LIBERO client
    (third_party/openpi/examples/libero/main.py:117-121) resizes to 224x224 with
    `resize_with_pad` before sending, so fixtures do exactly the same.
    """
    a = np.asarray(img)
    if a.ndim == 3 and a.shape[0] in (1, 3) and a.shape[-1] not in (1, 3):
        a = np.transpose(a, (1, 2, 0))
    if a.dtype != np.uint8:
        a = np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(a, IMAGE_SIZE, IMAGE_SIZE))


def libero_frames(n: int = 32, episodes: Sequence[int] = (0, 1, 2, 3)) -> list[dict]:
    """`n` raw LIBERO observations, spread evenly across the given episodes."""
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(LIBERO_REPO_ID, episodes=list(episodes))
    indices = np.linspace(0, len(ds) - 1, n).round().astype(int)
    frames = []
    for i in indices:
        item = ds[int(i)]
        prompt = item.get("task")
        if prompt is None:
            prompt = ds.meta.tasks[int(np.asarray(item["task_index"]))]
        frames.append(
            {
                "observation/image": _to_uint8_hwc(item["image"]),
                "observation/wrist_image": _to_uint8_hwc(item["wrist_image"]),
                "observation/state": np.asarray(item["state"], dtype=np.float32),
                "prompt": str(prompt),
            }
        )
    return frames


def to_droid_obs(libero_obs: dict) -> dict:
    """Rearrange a LIBERO observation into DROID's input keys.

    Parity checks test the math, not the task, so any real images work (spec §8b).
    LIBERO's 8-number state is split into 7 "joints" + 1 "gripper" to fit DROID's layout.
    """
    state = libero_obs["observation/state"]
    return {
        "observation/exterior_image_1_left": libero_obs["observation/image"],
        "observation/wrist_image_left": libero_obs["observation/wrist_image"],
        "observation/joint_position": state[:7],
        "observation/gripper_position": state[7:8],
        "prompt": libero_obs["prompt"],
    }
