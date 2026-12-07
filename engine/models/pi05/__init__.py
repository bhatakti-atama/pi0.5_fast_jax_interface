"""π0.5 in plain JAX. Reads openpi's checkpoints; never imports openpi (spec §5)."""

import sys
from pathlib import Path

# The engine shares the project's pure-numpy data formats (reference/parity_data.py,
# fixtures.py, metrics.py) and benchmark helpers (benchlib.py) with Phase 1. pytest adds
# reference/ through pytest.ini; this makes scripts run with `python -m` work too.
_REFERENCE = Path(__file__).resolve().parents[3] / "reference"
if str(_REFERENCE) not in sys.path:
    sys.path.append(str(_REFERENCE))
