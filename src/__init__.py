# CODE REVIEW: PASSED - 2026-04-21
# Verified: package init only
"""Emotion vector reproduction pipeline."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"


def _resolve_outputs_dir() -> Path:
    # EMOTION_OUTPUTS_DIR allows side-tree experiments (e.g. the multi-emotion
    # compound-linearity run) to live under their own root without colliding with
    # the main outputs/ artifacts. Set it to a name relative to PROJECT_ROOT or
    # to an absolute path. Unset → default outputs/.
    env = os.environ.get("EMOTION_OUTPUTS_DIR")
    if not env:
        return PROJECT_ROOT / "outputs"
    p = Path(env).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p)


OUTPUTS_DIR = _resolve_outputs_dir()


def _resolve_analysis_dir() -> Path:
    # Follow-up result tables/plots (src.analysis_utils and scripts/followup/)
    # must stay with the stimulus tree they were computed from, otherwise runs on
    # outputs/ and outputs_followup/ write to the same analysis/<model_tag>/ dirs.
    # EMOTION_ANALYSIS_DIR wins if set; else a side tree named outputs<X> maps to
    # analysis<X> (outputs_followup -> analysis_followup); else analysis/.
    env = os.environ.get("EMOTION_ANALYSIS_DIR")
    if env:
        p = Path(env).expanduser()
        return p if p.is_absolute() else (PROJECT_ROOT / p)
    name = OUTPUTS_DIR.name
    if name != "outputs" and name.startswith("outputs"):
        return PROJECT_ROOT / ("analysis" + name[len("outputs"):])
    return PROJECT_ROOT / "analysis"


ANALYSIS_DIR = _resolve_analysis_dir()
