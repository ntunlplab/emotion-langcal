# CODE REVIEW: PASSED - 2026-04-21
# Verified: path bootstrap only
"""Allow running scripts via `python scripts/NN_*.py` without installing the package."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
