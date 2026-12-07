"""Host-side steps before and after the model: raw robot observation in, robot actions out.

What openpi's `policy.infer` does around the model (policies/policy_config.py:78-88), in order:

  inputs:  robot keys → model keys (LiberoInputs / DroidInputs)
           → normalize the state (quantiles: map [q01, q99] to [-1, 1])
           → resize images to 224x224 with letterboxing (ResizeImages)
           → tokenize the prompt; for pi05_droid the *normalized* state is written into it
             as 256-bin integers (TokenizePrompt)
           → zero-pad the state to 32 (PadStatesAndActions)
           → images uint8 → float32 in [-1, 1] (Observation.from_dict)
  outputs: un-normalize the actions (quantiles) → keep the robot's first 7 (libero) or 8 (droid)

All numpy, on the CPU: this runs once per request and is tiny next to the model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sentencepiece
from PIL import Image

from models.pi05 import assets
from models.pi05.config import Pi05Config
from parity_data import ModelInputs


@dataclass(frozen=True)
class NormStats:
    q01: np.ndarray  # float64, like openpi (json → numpy)
    q99: np.ndarray


def load_norm_stats(ckpt_dir: Path, asset_id: str) -> dict[str, NormStats]:
    data = json.loads((Path(ckpt_dir) / "assets" / asset_id / "norm_stats.json").read_text())["norm_stats"]
    return {k: NormStats(np.asarray(v["q01"]), np.asarray(v["q99"])) for k, v in data.items()}


class Tokenizer:
    """PaliGemma's SentencePiece tokenizer, used exactly as openpi's PaligemmaTokenizer.tokenize."""

    def __init__(self, path: Path, max_len: int):
        self._max_len = max_len
        self._sp = sentencepiece.SentencePieceProcessor(model_proto=Path(path).read_bytes())

    def tokenize(self, prompt: str, state: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        if state is not None:
            # π0.5 "discrete state": each normalized value in [-1, 1] becomes one of 256 bins, as text.
            bins = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
            full = f"Task: {cleaned}, State: {' '.join(map(str, bins))};\nAction: "
            tokens = self._sp.encode(full, add_bos=True)
        else:
            tokens = self._sp.encode(cleaned, add_bos=True) + self._sp.encode("\n")
        n = len(tokens)
        if n < self._max_len:
            mask = [True] * n + [False] * (self._max_len - n)
            tokens = tokens + [0] * (self._max_len - n)
        else:
            tokens, mask = tokens[: self._max_len], [True] * self._max_len  # openpi truncates (and warns)
        return np.asarray(tokens, np.int32), np.asarray(mask, np.bool_)


def resize_with_pad(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """Letterbox resize, a copy of openpi_client.image_tools.resize_with_pad (PIL bilinear, zero padding).

    Keeps the aspect ratio: a 480x640 camera image becomes 168x224 centered in black bars.
    """
    if img.shape[:2] == (height, width):
        return img
    im = Image.fromarray(img)
    cur_w, cur_h = im.size
    ratio = max(cur_w / width, cur_h / height)
    new_h, new_w = int(cur_h / ratio), int(cur_w / ratio)
    resized = im.resize((new_w, new_h), resample=Image.BILINEAR)
    canvas = Image.new(resized.mode, (width, height), 0)
    canvas.paste(resized, (max(0, int((width - new_w) / 2)), max(0, int((height - new_h) / 2))))
    return np.asarray(canvas)


def _parse_image(image) -> np.ndarray:
    """openpi's _parse_image: float images in [0, 1] → uint8; channels-first → channels-last."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))
    return image


class Preprocessor:
    def __init__(self, cfg: Pi05Config, norm_stats: dict[str, NormStats], tokenizer: Tokenizer):
        self.cfg = cfg
        self.norm = norm_stats
        self.tok = tokenizer

    def _robot_to_model(self, obs: dict) -> tuple[np.ndarray, list[np.ndarray], str]:
        """The LiberoInputs / DroidInputs key mapping: (state, [base, left wrist, right wrist], prompt)."""
        if self.cfg.name == "pi05_droid":
            gripper = np.asarray(obs["observation/gripper_position"])
            if gripper.ndim == 0:
                gripper = gripper[np.newaxis]
            state = np.concatenate([obs["observation/joint_position"], gripper])
            base = _parse_image(obs["observation/exterior_image_1_left"])
            wrist = _parse_image(obs["observation/wrist_image_left"])
        else:
            state = np.asarray(obs["observation/state"])
            base = _parse_image(obs["observation/image"])
            wrist = _parse_image(obs["observation/wrist_image"])
        prompt = obs["prompt"]
        if not isinstance(prompt, (str, bytes)):
            prompt = np.asarray(prompt).item()  # 0-d numpy string (as stored in fixtures)
        if isinstance(prompt, bytes):
            prompt = prompt.decode("utf-8")  # e.g. replayed RLDS data; openpi's DroidInputs does the same
        return state, [base, wrist, np.zeros_like(base)], prompt

    def inputs(self, raw_obs: dict) -> ModelInputs:
        state, images, prompt = self._robot_to_model(raw_obs)
        s = self.norm["state"]
        d = state.shape[-1]
        # Quantile normalization in float64 (numpy promotes with the float64 stats), as in openpi.
        state = (state - s.q01[..., :d]) / (s.q99[..., :d] - s.q01[..., :d] + 1e-6) * 2.0 - 1.0
        n = self.cfg.siglip.image_size
        images = [resize_with_pad(im, n, n) for im in images]
        tokens, token_mask = self.tok.tokenize(prompt, state if self.cfg.discrete_state_input else None)
        state = np.pad(state, (0, self.cfg.action_dim - d)).astype(np.float32)
        model_images = np.stack([im.astype(np.float32) / 255.0 * 2.0 - 1.0 for im in images])
        return ModelInputs(
            images=model_images.astype(np.float32),
            # Slots the config never fills are zero images with mask False (openpi's behavior).
            image_masks=np.array([i in self.cfg.present_slots for i in range(self.cfg.num_slots)]),
            tokens=tokens,
            token_mask=token_mask,
            state=state,
        )

    def outputs(self, model_actions: np.ndarray) -> np.ndarray:
        """[H, 32] model actions → [H, robot_action_dim] robot actions (float64, like openpi)."""
        a = self.norm["actions"]
        d = a.q01.shape[-1]
        x = np.asarray(model_actions)
        x = np.concatenate([(x[..., :d] + 1.0) / 2.0 * (a.q99 - a.q01 + 1e-6) + a.q01, x[..., d:]], axis=-1)
        return np.asarray(x[..., : self.cfg.robot_action_dim])


def load_preprocessor(cfg: Pi05Config) -> Preprocessor:
    """Preprocessor with this config's norm stats (from the checkpoint) and the PaliGemma tokenizer."""
    ckpt = assets.checkpoint_dir(cfg.name)
    return Preprocessor(cfg, load_norm_stats(ckpt, cfg.norm_asset_id), Tokenizer(assets.tokenizer_path(), cfg.max_token_len))
