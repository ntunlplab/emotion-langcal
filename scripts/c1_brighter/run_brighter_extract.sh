#!/usr/bin/env bash
# BRIGHTER activations (App. D.2, Table 13) for the four steering models. GPU.
#
#   python scripts/c1_brighter/prepare_brighter.py     # test split -> outputs_brighter/<lang>/stories/
#   bash scripts/c1_brighter/run_brighter_extract.sh
#   python scripts/c1_brighter/analyze_brighter.py --models all --act_suffix skip1
#   python scripts/c1_brighter/report_brighter.py --suffix skip1
#
# Human text has no prompt echo, so only the first token (an attention sink) is dropped
# before mean-pooling. The paper's runs used float16 (set MODEL_DTYPE=bfloat16 to change).
set -u
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python}"
LANGS="${LANGS:-en zh de es pt sw yo}"
MODELS="${MODELS:-ministral:large:8 qwen3:8b:16 qwen:medium:16 gemma:e4b:16}"   # family:scale:batch
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export EMOTION_OUTPUTS_DIR="$PWD/outputs_brighter"
for spec in $MODELS; do
  IFS=: read -r fam scale bs <<<"$spec"
  for L in $LANGS; do
    echo "== [$(date '+%F %T')] $fam/$scale $L"
    "$PY" scripts/02_extract_activations.py --family "$fam" --scale "$scale" --variant instruct \
      --language "$L" --stories_file "outputs_brighter/$L/stories/brighter_test.jsonl" \
      --skip_first_n_tokens 1 --activation_suffix skip1 \
      --model_dtype "${MODEL_DTYPE:-float16}" --batch_size "$bs" || echo "!! FAILED $fam/$scale $L"
  done
done
