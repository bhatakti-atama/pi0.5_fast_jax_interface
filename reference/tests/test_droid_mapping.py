import numpy as np

from frames import to_droid_obs


def test_to_droid_obs_mapping():
    lib = {"observation/image": np.ones((224, 224, 3), np.uint8),
           "observation/wrist_image": np.zeros((224, 224, 3), np.uint8),
           "observation/state": np.arange(8.0), "prompt": "x"}
    d = to_droid_obs(lib)
    assert np.array_equal(d["observation/joint_position"], np.arange(7.0))
    assert np.array_equal(d["observation/gripper_position"], [7.0])
    assert d["observation/exterior_image_1_left"] is lib["observation/image"]
