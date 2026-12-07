import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import pytest

from models.pi05.config import get_config
from models.pi05.weights import (
    expected_shapes, flatten, from_openpi_tree, load_params, random_params, read_openpi_arrays,
)
from tests.helpers import CHECKPOINT_ROOT


def test_random_params_match_expected_shapes():
    cfg = get_config("tiny")
    flat = flatten(random_params(cfg, jax.random.key(0)))
    exp = expected_shapes(cfg)
    assert set(flat) == set(exp)
    for k, v in flat.items():
        assert v.shape == exp[k], k
        assert v.dtype == jnp.bfloat16, k


def test_expected_shapes_real_config():
    exp = expected_shapes(get_config("pi05_libero"))
    assert exp["llm/layers/q"] == (18, 8, 2048, 256)
    assert exp["expert/layers/kv"] == (18, 2, 1, 1024, 256)
    assert exp["siglip/layers/q/kernel"] == (27, 1152, 16, 72)
    assert exp["embed"] == (257152, 2048)
    assert exp["expert/final_norm/kernel"] == (1024, 3072)


def _checkpoint_metadata_flat(config="pi05_libero"):
    with ocp.PyTreeCheckpointer() as ckptr:
        meta = ckptr.metadata(CHECKPOINT_ROOT / config / "params")
    tree = meta.item_metadata.tree if hasattr(meta, "item_metadata") else meta
    out = {}

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, path + [k])
        else:
            # drop the leading "params" and, when present, openpi's trailing "value"
            out["/".join(path[1:-1] if path[-1] == "value" else path[1:])] = node

    walk(tree, [])
    return out


@pytest.mark.checkpoint
@pytest.mark.parametrize("config", ["pi05_libero", "pi05_droid"])
def test_mapping_covers_checkpoint_exactly(config):
    flat = _checkpoint_metadata_flat(config)
    stand_ins = {k: np.zeros((1,), np.float32) for k in flat}
    mapped = flatten(from_openpi_tree(stand_ins))  # raises on unmapped or duplicate keys
    exp = expected_shapes(get_config("pi05_libero"))
    assert set(mapped) == set(exp)
    # Shapes: map the real metadata shapes through the same renaming.
    names = from_openpi_tree({k: k for k in flat})
    for engine_key, openpi_key in flatten(names).items():
        assert tuple(flat[openpi_key].shape) == exp[engine_key], engine_key


@pytest.mark.checkpoint
def test_load_params_dtype_and_values():
    cfg = get_config("pi05_libero")
    params = load_params(CHECKPOINT_ROOT / "pi05_libero" / "params", cfg)
    flat = flatten(params)
    assert all(v.dtype == jnp.bfloat16 for v in flat.values())
    # Read just this one array in float32 (a full float32 restore would need 12.4 GB of RAM).
    ref = read_openpi_arrays(CHECKPOINT_ROOT / "pi05_libero" / "params", ["action_out_proj/bias"])["action_out_proj/bias"]
    assert ref.dtype == np.float32
    assert np.array_equal(np.asarray(flat["action_out/bias"]), ref.astype(jnp.bfloat16))


@pytest.mark.checkpoint
@pytest.mark.parametrize("config", ["pi05_libero", "pi05_droid"])
def test_read_arrays_handles_both_checkpoint_layouts(config):
    # pi05_libero's array names end in "/value" (saved from nnx state); pi05_droid's don't.
    out = read_openpi_arrays(CHECKPOINT_ROOT / config / "params", ["action_out_proj/bias"])
    assert list(out) == ["action_out_proj/bias"] and out["action_out_proj/bias"].shape == (32,)
