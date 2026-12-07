"""Where the checkpoint and tokenizer live on disk, downloading them on first use.

Same cache layout as openpi (~/.cache/openpi/...), so a machine that already ran
openpi (the desktop, or a Colab session after Phase 1's cells) downloads nothing.

Downloads go through gcsfs with an anonymous token: openpi's buckets are public,
and an anonymous connection avoids two failures Phase 1 hit (a stale gcloud login
giving "401 Invalid Credentials", and Colab's gsutil refusing large multi-part
files). See reference/openpi_runner.py.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

CACHE = Path(os.environ.get("OPENPI_DATA_HOME", Path.home() / ".cache" / "openpi"))


def _download(gs_path: str, local: Path) -> Path:
    import gcsfs  # imported here so tests that never download don't pay for it

    fs = gcsfs.GCSFileSystem(token="anon")
    tmp = local.with_name(local.name + ".partial")
    # A leftover .partial is an interrupted earlier download: discard it. Otherwise fsspec would
    # copy *into* it (tmp/<name>/...), and the half-written files would be renamed into the cache.
    if tmp.is_dir():
        shutil.rmtree(tmp)
    elif tmp.exists():
        tmp.unlink()
    print(f"downloading {gs_path} -> {local} (first use only)")
    fs.get(gs_path, str(tmp), recursive=fs.isdir(gs_path))
    tmp.rename(local)  # rename last, so an interrupted download never looks complete
    return local


def checkpoint_dir(config_name: str) -> Path:
    """~/.cache/openpi/openpi-assets/checkpoints/<config>/ (holds params/ and assets/)."""
    local = CACHE / "openpi-assets" / "checkpoints" / config_name
    if (local / "params").exists():
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    return _download(f"openpi-assets/checkpoints/{config_name}", local)


def tokenizer_path() -> Path:
    """PaliGemma's SentencePiece model, the tokenizer openpi uses for prompts."""
    local = CACHE / "big_vision" / "paligemma_tokenizer.model"
    if local.exists():
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    return _download("big_vision/paligemma_tokenizer.model", local)
