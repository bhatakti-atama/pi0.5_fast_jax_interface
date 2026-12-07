"""Opt-in persistent compilation cache: keep compiled programs on disk between processes.

The first call of a jitted function compiles it (~2.5 s for E0 on the v5e). With a cache
directory set, JAX stores the compiled binary there, keyed by the program, the device and
the JAX version, and a later process with the same program loads it instead of compiling.
This changes startup time only; per-call latency is the same program either way.

Call `enable_compile_cache` before the first compile in the process.
"""

from __future__ import annotations

from pathlib import Path

import jax


def enable_compile_cache(path: Path) -> Path:
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(path))
    # JAX caches only programs that took >= 1 s to compile and are big enough by default;
    # cache everything, so small programs (and the CPU tests) behave like the real one.
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    return path
