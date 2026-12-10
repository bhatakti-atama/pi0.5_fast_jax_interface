"""π0.5 model configurations: every size and setting the engine needs, in one place.

The numbers come from openpi (third_party/openpi/src/openpi/models/gemma.py::get_config,
siglip.py::decode_variant("So400m/14"), pi0_config.py, training/config.py) and are
listed in the spec §4.1. The engine never reads openpi's code at runtime; it reads these.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from models.pi05.options import EngineOptions


@dataclass(frozen=True)
class GemmaConfig:
    """One transformer stack: Gemma 2B (the language model) or gemma_300m (the action expert)."""

    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int  # 1 = multi-query attention: all query heads share one key/value head
    head_dim: int


@dataclass(frozen=True)
class SiglipConfig:
    """The image encoder (a ViT): turns each 224x224 camera image into 256 tokens."""

    image_size: int
    patch: int
    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    out_dim: int  # the head projects image tokens to the language model's width

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch) ** 2


@dataclass(frozen=True)
class Pi05Config:
    name: str
    action_horizon: int  # action tokens per chunk (= suffix length)
    discrete_state_input: bool  # True: the robot state is written into the prompt as text
    robot_action_dim: int  # the model outputs 32 values per step; the robot uses the first N
    norm_asset_id: str  # where norm_stats.json lives inside the checkpoint's assets/ folder
    llm: GemmaConfig
    expert: GemmaConfig
    siglip: SiglipConfig
    action_dim: int = 32
    max_token_len: int = 200
    num_steps: int = 10
    vocab_size: int = 257_152
    num_slots: int = 3  # camera slots: base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb
    # The slots this config ever fills, fixed per config (never guessed from the pixels).
    # openpi's LiberoInputs / DroidInputs always send slot 2 as a zero image with mask False.
    # A config that fills all 3 keeps the default, and E2's skip then removes nothing.
    present_slots: tuple[int, ...] = (0, 1, 2)
    # E3: the prompt lengths the engine compiles for. Each request runs at the smallest bucket
    # that holds its real tokens (models/pi05/buckets.py). The last bucket must be max_token_len,
    # so every prompt the tokenizer can produce has a bucket.
    token_buckets: tuple[int, ...] = (32, 64, 128, 200)

    def __post_init__(self):
        b = self.token_buckets
        if not b or any(x <= 0 for x in b) or any(x >= y for x, y in zip(b, b[1:])) or b[-1] != self.max_token_len:
            raise ValueError(
                f"{self.name}: token_buckets must be non-empty, positive, strictly increasing and end at "
                f"max_token_len={self.max_token_len}; got {b!r}"
            )
        s = self.present_slots
        if not s or list(s) != sorted(set(s)) or not all(0 <= i < self.num_slots for i in s):
            raise ValueError(
                f"{self.name}: present_slots must be a non-empty, sorted, duplicate-free tuple of slot "
                f"indices in range({self.num_slots}); got {s!r}"
            )

    @property
    def prefix_len(self) -> int:
        """E0's prefix: every slot, present or not, plus the padded prompt."""
        return self.num_slots * self.siglip.num_patches + self.max_token_len

    def prefix_len_for(self, opts: EngineOptions) -> int:
        if opts.skip_absent_slots:
            return len(self.present_slots) * self.siglip.num_patches + self.max_token_len
        return self.prefix_len


_GEMMA_2B = GemmaConfig(width=2048, depth=18, mlp_dim=16_384, num_heads=8, num_kv_heads=1, head_dim=256)
_GEMMA_300M = GemmaConfig(width=1024, depth=18, mlp_dim=4096, num_heads=8, num_kv_heads=1, head_dim=256)
_SO400M_14 = SiglipConfig(image_size=224, patch=14, width=1152, depth=27, mlp_dim=4304, num_heads=16, out_dim=2048)

_CONFIGS = {
    "pi05_libero": Pi05Config(
        name="pi05_libero", action_horizon=10, discrete_state_input=False, robot_action_dim=7,
        norm_asset_id="physical-intelligence/libero", llm=_GEMMA_2B, expert=_GEMMA_300M, siglip=_SO400M_14,
        present_slots=(0, 1),
    ),
    "pi05_droid": Pi05Config(
        name="pi05_droid", action_horizon=15, discrete_state_input=True, robot_action_dim=8,
        norm_asset_id="droid", llm=_GEMMA_2B, expert=_GEMMA_300M, siglip=_SO400M_14,
        present_slots=(0, 1),
    ),
    # Same structure, tiny sizes: lets unit tests run the whole model on random weights in seconds.
    "tiny": Pi05Config(
        name="tiny", action_horizon=4, discrete_state_input=False, robot_action_dim=7, norm_asset_id="tiny",
        llm=GemmaConfig(width=64, depth=2, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=16),
        expert=GemmaConfig(width=32, depth=2, mlp_dim=64, num_heads=8, num_kv_heads=1, head_dim=16),
        siglip=SiglipConfig(image_size=28, patch=14, width=32, depth=2, mlp_dim=64, num_heads=2, out_dim=64),
        max_token_len=12, vocab_size=300, present_slots=(0, 1), token_buckets=(4, 8, 12),
    ),
}

ConfigName = Literal["pi05_libero", "pi05_droid", "tiny"]


def get_config(name: ConfigName) -> Pi05Config:
    try:
        return _CONFIGS[name]
    except KeyError:
        raise ValueError(f"unknown config {name!r}; known: {sorted(_CONFIGS)}") from None
