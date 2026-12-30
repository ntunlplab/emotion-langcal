#!/usr/bin/env bash
# English human-written text (App. D.2, Tables 13 bottom and 14): EmpatheticDialogues and GoEmotions, read by
# Ministral-3 14B with the first token dropped before mean-pooling. GPU.
#
#   python scripts/import_human_stories.py      # needs data/human_raw/{ed,goemotions}
#   bash scripts/c1_brighter/run_human_extract_skip1.sh
#   python scripts/15b_human_probe_scan.py --tree_suffix _skip1     # Table 14
#   python scripts/c1_brighter/compare_human_skip.py                # Table 13 bottom
#
# The human corpora have no topic-matched neutral texts, so their directions are
# contrasted with the 100 neutral sentences of data/neutral_prompts.txt (neutral.npy),
# without denoising.
set -u
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python}"
MODELS="${MODELS:-ministral:large:4}"          # family:scale:batch
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
for ds in ed ge; do
  mkdir -p "outputs_human_${ds}_skip1/en/stories"
  cp -n outputs_human_${ds}/en/stories/*.jsonl "outputs_human_${ds}_skip1/en/stories/"
  export EMOTION_OUTPUTS_DIR="$PWD/outputs_human_${ds}_skip1"
  for spec in $MODELS; do
    IFS=: read -r fam scale bs <<<"$spec"
    echo "== [$(date '+%F %T')] $ds $fam/$scale"
    "$PY" scripts/02_extract_activations.py --family "$fam" --scale "$scale" --variant instruct \
      --language en --story_split both --skip_first_n_tokens 1 \
      --model_dtype "${MODEL_DTYPE:-float16}" --batch_size "$bs" || { echo "!! FAILED $ds $fam"; continue; }
    "$PY" scripts/03_compute_vectors.py --family "$fam" --scale "$scale" --variant instruct \
      --language en --no_denoise --skip_logit_lens
  done
done
