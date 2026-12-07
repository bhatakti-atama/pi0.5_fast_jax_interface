import os
import subprocess
import sys
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parents[1]


def test_compile_cache_dir_created_and_filled(tmp_path):
    # A subprocess: jax's cache settings are process-global and must be set before the first compile.
    d = tmp_path / "does" / "not" / "exist"
    code = (
        "from pathlib import Path\n"
        "from models.pi05.compile_cache import enable_compile_cache\n"
        f"assert enable_compile_cache(Path({str(d)!r})) == Path({str(d)!r}).resolve()\n"
        "import jax, jax.numpy as jnp\n"
        "jax.block_until_ready(jax.jit(lambda x: x @ x)(jnp.ones((64, 64))))\n"
    )
    env = {**os.environ, "PYTHONPATH": f"{ENGINE_DIR}{os.pathsep}{ENGINE_DIR.parent / 'reference'}"}
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ENGINE_DIR, env=env)
    assert d.is_dir() and any(d.iterdir())


def test_bench_records_compile_cache_dir(tmp_path):
    import json

    import numpy as np

    from bench import bench_engine
    from fixtures import Fixture
    from tests.test_engine import tiny_engine

    fixtures = [Fixture(id="f00", obs={"seed": 0}, noise=np.zeros((4, 32), np.float32))]
    path = bench_engine.run(tiny_engine(), fixtures, iters=2, label="t", results_root=tmp_path,
                            compile_cache_dir="/some/dir")
    assert json.loads(path.read_text())["results"]["compile_cache_dir"] == "/some/dir"
