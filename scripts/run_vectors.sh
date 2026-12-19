#!/usr/bin/env bash
# Emotion vectors of the paper (Section 3.1) for one reader model, all 14 languages. CPU.
#
#   bash scripts/run_vectors.sh <family> <scale>
#
# 1. scripts/03_compute_vectors.py writes the payload layout (target layer, metadata).
# 2. scripts/rq1_rerun/02_topic_matched_vectors.py replaces the vectors with the
#    topic-paired contrast against the topic-matched neutral narratives, at every layer,
#    from all 100 topics, without denoising (the step-1 payload is kept as
#    emotion_vectors.sentence_denoised.pkl).
#      -> outputs/<lang>/vectors/<tag>/emotion_vectors.pkl
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
FAMILY="${1:?usage: run_vectors.sh <family> <scale>}"; SCALE="${2:?}"
LANGS="${LANGS:-en zh ko ja fr de pt es ar it nl sw yo ps}"
export PYTHONNOUSERSITE=1
TAG=$("$PY" -c "
from src.common import resolve_model_id, short_model_tag
print(short_model_tag(resolve_model_id('$SCALE','instruct','$FAMILY')['hf_id']))")
for L in $LANGS; do
  "$PY" scripts/03_compute_vectors.py --family "$FAMILY" --scale "$SCALE" --variant instruct \
    --language "$L" --skip_logit_lens
done
"$PY" scripts/rq1_rerun/02_topic_matched_vectors.py --models "$TAG" --languages $LANGS
