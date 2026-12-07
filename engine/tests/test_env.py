import jax
import orbax.checkpoint as ocp
import pytest

from tests.helpers import CHECKPOINT_ROOT


def test_jax_version():
    assert jax.__version__ == "0.12.1"


def test_cpu_default():
    assert jax.default_backend() == "cpu"


@pytest.mark.checkpoint
def test_orbax_reads_openpi_checkpoint():
    # Pins that this (newer) orbax can read openpi's OCDBT checkpoint format.
    with ocp.PyTreeCheckpointer() as ckptr:
        meta = ckptr.metadata(CHECKPOINT_ROOT / "pi05_libero" / "params")
    tree = meta.item_metadata.tree if hasattr(meta, "item_metadata") else meta
    leaf = tree["params"]["PaliGemma"]["llm"]["layers"]["mlp"]["linear"]["value"]
    assert tuple(leaf.shape) == (18, 16384, 2048)
