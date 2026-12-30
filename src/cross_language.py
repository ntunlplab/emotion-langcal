"""Plotting metadata for `scripts/09_cross_language_geometry.py`: emotion valence /
arousal lookup, valence colours, and a valence-based emotion ordering.

The cross-language geometry itself (joint PCA, RSA, Procrustes, matched vs mismatched
cosines) is computed in scripts/09_cross_language_geometry.py for any language list;
the numbers in the paper come from scripts/rq1_rerun/10_geometry_tables.py.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Sequence, Tuple

from .emotion_metadata import EMOTION_METADATA

logger = logging.getLogger(__name__)


# ---------- emotion metadata ----------

VALENCE_COLORS = {"positive": "#d62728", "negative": "#1f77b4", "neutral": "#7f7f7f"}
LANGUAGE_COLORS = {"en": "#2ca02c", "zh": "#ff7f0e", "ko": "#9467bd"}
LANGUAGE_MARKERS = {"en": "o", "zh": "s", "ko": "^"}


def emotion_metadata_for(emotion: str) -> Dict[str, object]:
    """Return {valence, arousal} for an emotion, falling back to neutral / 0.5."""
    if emotion in EMOTION_METADATA:
        return EMOTION_METADATA[emotion]
    logger.warning("No metadata for emotion '%s'; using valence=neutral, arousal=0.5", emotion)
    return {"valence": "neutral", "valence_score": 0.0, "arousal": 0.50}


def arousal_to_alpha(arousal: float) -> float:
    """Map arousal in [0, 1] to alpha in [0.25, 1.0]."""
    a = max(0.0, min(1.0, float(arousal)))
    return 0.25 + 0.75 * a


# ---------- common-emotion ordering ----------

VALENCE_SORT_ORDER = {"positive": 0, "neutral": 1, "negative": 2}


def order_emotions_by_valence(emotions: Sequence[str]) -> List[str]:
    """Sort by (valence-bucket, alphabetical) using EMOTION_METADATA.

    Used for bar-plot ordering. Keeps the same ordering across languages so
    per-language bar plots are directly comparable.
    """
    def key(e: str) -> Tuple[int, str]:
        meta = emotion_metadata_for(e)
        return (VALENCE_SORT_ORDER.get(str(meta["valence"]), 1), e)
    return sorted(emotions, key=key)
