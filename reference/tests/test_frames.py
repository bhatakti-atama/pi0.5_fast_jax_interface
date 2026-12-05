import numpy as np
import pytest

from frames import libero_frames

pytestmark = pytest.mark.slow

def test_libero_frames_format():
    fr = libero_frames(n=4, episodes=(0,))
    assert len(fr) == 4
    f = fr[0]
    assert f["observation/image"].shape == (224, 224, 3) and f["observation/image"].dtype == np.uint8
    assert f["observation/wrist_image"].shape == (224, 224, 3)
    assert f["observation/state"].shape == (8,)
    assert isinstance(f["prompt"], str) and len(f["prompt"]) > 0

def test_images_are_real_not_blank():
    f = libero_frames(n=1, episodes=(0,))[0]
    assert f["observation/image"].std() > 5           # a real scene, not zeros/constant

