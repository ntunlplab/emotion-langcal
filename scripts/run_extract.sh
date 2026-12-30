#!/usr/bin/env bash
# Activations for one reader model in all 14 languages (GPU).
#
#   bash scripts/run_extract.sh <family> <scale> [--tp]
#   e.g. bash scripts/run_extract.sh ministral large --tp
#
# 1. emotional narratives, train and valid split, per-language opening-token offset
#    (config/languages.yaml skip_first_n_tokens; Table 10)
#      -> outputs/<lang>/activations/<tag>/activations.{train,valid}.npy
# 2. topic-matched neutral narratives, offset neutral_skip_tokens
#      -> outputs/<lang>/activations/<tag>/activations.neutralnarr.npy
# 3. with --tp (the four steering models only): every layer of the emotional and neutral
#    narratives of each split, the inputs of the topic-paired (Raw / Rotated) steering
#    directions  -> activations.{train,valid}.tp.npy and topics.{train,valid}.tp.json
#    TP_SKIP overrides the offset of this pass; the Ministral-3 14B runs used TP_SKIP=50
#    in every language, the other models the per-language offsets of step 1.
#
# The --tp pass needs <tree>/<lang>/stories/{train,valid}_stories.with_neutral.jsonl,
# which scripts/01_split_stories.py writes when stories.jsonl includes the neutral
# narratives (the main tree; the GPT-OSS tree has none and is not used for steering).
#
# Env: PYTHON (default python), LANGS, BATCH_SIZE (default 4), MODEL_DTYPE (overrides
# models.yaml, e.g. float16 on GPUs without bf16). EMOTION_OUTPUTS_DIR selects the tree
# (outputs_gpt for the second-generator stimuli).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
FAMILY="${1:?usage: run_extract.sh <family> <scale> [--tp]}"; SCALE="${2:?}"; TP="${3:-}"
LANGS="${LANGS:-en zh ko ja fr de pt es ar it nl sw yo ps}"
BS="${BATCH_SIZE:-4}"
DT=(); [ -n "${MODEL_DTYPE:-}" ] && DT=(--model_dtype "$MODEL_DTYPE")
TREE="${EMOTION_OUTPUTS_DIR:-outputs}"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false

for L in $LANGS; do
  echo "== [$L] emotional narratives"
  "$PY" scripts/02_extract_activations.py --family "$FAMILY" --scale "$SCALE" --variant instruct \
    --language "$L" --story_split both --batch_size "$BS" ${DT[@]+"${DT[@]}"}
done

echo "== neutral narratives"
"$PY" scripts/rq1_rerun/01_extract_neutral_narratives.py --family "$FAMILY" --scale "$SCALE" \
  --languages $LANGS --batch_size "$BS" ${DT[@]+"${DT[@]}"}

[ "$TP" = "--tp" ] || exit 0
TAG=$("$PY" -c "
from src.common import resolve_model_id, short_model_tag
print(short_model_tag(resolve_model_id('$SCALE','instruct','$FAMILY')['hf_id']))")
for L in $LANGS; do
  SKIP="${TP_SKIP:-$("$PY" -c "
import yaml; print(yaml.safe_load(open('config/languages.yaml'))['languages']['$L'].get('skip_first_n_tokens', 50))")}"
  OUT="$TREE/$L/activations/$TAG"
  for SP in train valid; do
    [ -f "$OUT/activations.$SP.tp.npy" ] && continue
    WN="$TREE/$L/stories/${SP}_stories.with_neutral.jsonl"
    [ -s "$WN" ] || { echo "!! missing $WN; run scripts/01_split_stories.py on a stories.jsonl that includes the neutral narratives" >&2; exit 1; }
    echo "== [$L/$SP] all-layer emotional + neutral narratives (skip $SKIP)"
    "$PY" scripts/followup/02_extract_activations.py --family "$FAMILY" --scale "$SCALE" \
      --variant instruct --language "$L" \
      --stories_file "$WN" \
      --store_layers all --skip_first_n_tokens "$SKIP" --activation_suffix tp \
      --batch_size "$BS" ${DT[@]+"${DT[@]}"}
    for STEM in activations labels texts ids metadata topics; do
      for EXT in npy json; do
        [ -f "$OUT/$STEM.tp.$EXT" ] && mv "$OUT/$STEM.tp.$EXT" "$OUT/$STEM.$SP.tp.$EXT"
      done
    done
  done
done
