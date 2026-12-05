"""Loaded by pytest before any test module.

JAX reads XLA_PYTHON_CLIENT_PREALLOCATE when the GPU backend first starts, and
any test calling jax.devices() starts it. Setting it here, before anything
imports JAX, stops the first test from grabbing 75% of the 10 GB card up front.
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
