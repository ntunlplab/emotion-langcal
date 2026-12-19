"""Lightweight emotion metadata shared by plotting and validation helpers."""

from __future__ import annotations

from typing import Dict


EMOTION_METADATA: Dict[str, Dict[str, object]] = {
    "afraid":       {"valence": "negative", "valence_score": -0.85, "arousal": 0.90},
    "angry":        {"valence": "negative", "valence_score": -0.75, "arousal": 0.90},
    "anxious":      {"valence": "negative", "valence_score": -0.70, "arousal": 0.80},
    "blissful":     {"valence": "positive", "valence_score":  0.85, "arousal": 0.45},
    "brooding":     {"valence": "negative", "valence_score": -0.45, "arousal": 0.35},
    "calm":         {"valence": "positive", "valence_score":  0.25, "arousal": 0.10},
    "desperate":    {"valence": "negative", "valence_score": -0.90, "arousal": 0.95},
    "enthusiastic": {"valence": "positive", "valence_score":  0.75, "arousal": 0.90},
    "exasperated":  {"valence": "negative", "valence_score": -0.65, "arousal": 0.75},
    "gloomy":       {"valence": "negative", "valence_score": -0.65, "arousal": 0.25},
    "grateful":     {"valence": "positive", "valence_score":  0.65, "arousal": 0.35},
    "guilty":       {"valence": "negative", "valence_score": -0.55, "arousal": 0.35},
    "happy":        {"valence": "positive", "valence_score":  0.75, "arousal": 0.65},
    "hopeful":      {"valence": "positive", "valence_score":  0.55, "arousal": 0.45},
    "hostile":      {"valence": "negative", "valence_score": -0.75, "arousal": 0.85},
    "loving":       {"valence": "positive", "valence_score":  0.70, "arousal": 0.45},
    "nervous":      {"valence": "negative", "valence_score": -0.55, "arousal": 0.70},
    "proud":        {"valence": "positive", "valence_score":  0.60, "arousal": 0.60},
    "reflective":   {"valence": "negative", "valence_score": -0.15, "arousal": 0.20},
    "sad":          {"valence": "negative", "valence_score": -0.75, "arousal": 0.20},
}
