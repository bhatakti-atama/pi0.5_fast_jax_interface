import sys
import types

from models.pi05 import assets


class FakeFS:
    """Mimics fsspec's recursive get: if the destination exists, it copies INTO dst/<basename>."""

    def __init__(self, token):
        pass

    def isdir(self, path):
        return True

    def get(self, src, dst, recursive=False):
        from pathlib import Path
        dst = Path(dst)
        target = dst / Path(src).name if dst.exists() else dst
        (target / "params").mkdir(parents=True, exist_ok=True)
        (target / "params" / "_METADATA").write_text("complete")


def test_stale_partial_download_is_discarded(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "CACHE", tmp_path)
    monkeypatch.setitem(sys.modules, "gcsfs", types.SimpleNamespace(GCSFileSystem=FakeFS))
    stale = tmp_path / "openpi-assets" / "checkpoints" / "pi05_droid.partial"
    (stale / "params").mkdir(parents=True)  # an earlier download died here, half-written
    (stale / "params" / "half_written_array").write_text("junk")

    out = assets.checkpoint_dir("pi05_droid")
    assert (out / "params" / "_METADATA").read_text() == "complete"
    assert not (out / "params" / "half_written_array").exists()
    assert not (out / "pi05_droid").exists()  # no nested copy
