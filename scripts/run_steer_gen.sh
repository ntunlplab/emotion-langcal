#!/usr/bin/env bash
# Steering generation (Section 5) for one model: English source, 13 candidate targets,
# four arms, emotions happy / loving / sad / angry, 100 neutral openings per language. GPU.
#
#   bash scripts/run_steer_gen.sh <family> <scale> <target_layer>
#
# Paper runs:   ministral large 27   (Ministral-3 14B, inject 24-26)
#               qwen3 8b 24          (Qwen-3 8B, inject 21-23, float16)
#               MODEL_DTYPE=float16 bash scripts/run_steer_gen.sh qwen medium 18   (Qwen-2.5 7B, inject 15-17)
#               gemma e4b 28         (Gemma-4 E4B, inject 25-27)
# Injection is at the three layers below the target layer.
#
# The fixed-addition arms inject the single-layer direction stored in the train-only vector
# files, which scripts/followup/03_compute_vectors.py builds at round(n_layers * 2/3), and
# the probe instruments of run_steer_prep.sh use that layer too. For three models that is
# the target layer above; for Qwen-2.5 7B it is layer 19 (round(28 * 2/3)), while the
# runs read out at --target_layer 18 and inject at 15-17. The paper's Qwen-2.5 7B runs
# were made this way. The closed loop uses each injection layer's own direction instead.
#
# English to English (Appendix I.4): TARGETS=en. Its runs are tagged ..._en2en, as in the
# dataset and as scripts/followup/run_specificity.sh expects.
#
# Arms (run tags; paper names):
#   tp_raw_nr        Raw       topic-paired direction, fixed addition alpha = 0.1 * ||h||
#   tp_proc20_nr     Rotated   the same, Procrustes-mapped into the target inventory
#   ec_raw_nr        LangCal   centered inventory, fixed addition
#   ec_raw_sp_both   closed loop (setpoint controller), gains 1 and 2
# Conditions: same (target-language direction), cross (English direction), opposite
# (negated English direction; not defined for the closed loop), and the no-intervention
# baseline, which every run generates. Judge afterwards with scripts/run_steer_judge.sh.
# Outputs: analysis/<tag>/steering_generation_<arm>_L<TL>_sem200_<lang>/generations*.jsonl
# Rerunning resumes from generations.jsonl.
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
FAMILY="${1:?usage: run_steer_gen.sh <family> <scale> <target_layer>}"; SCALE="${2:?}"; TL="${3:?}"
TARGETS="${TARGETS:-zh ko ja fr de pt es ar it nl sw yo ps}"
ARMS="${ARMS:-ec_actadd tp_actadd tp_proc20 setpoint}"
INJ="$((TL-3)),$((TL-2)),$((TL-1))"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DTYPE="${MODEL_DTYPE:-$("$PY" -c "
from src.common import resolve_model_id
print(resolve_model_id('$SCALE','instruct','$FAMILY').get('dtype','bfloat16'))")}"

arm_args () {
  case "$1" in
    ec_actadd) echo "--vector_method emotion_centered --align none --scale_mode norm_relative --conditions same,cross,opposite --alphas_gen 0.1" ;;
    tp_actadd) echo "--vector_method topic_paired --align none --scale_mode norm_relative --conditions same,cross,opposite --alphas_gen 0.1" ;;
    tp_proc20) echo "--vector_method topic_paired --align procrustes_span --align_fit all --scale_mode norm_relative --conditions same,cross,opposite --alphas_gen 0.1" ;;
    setpoint)  echo "--vector_method emotion_centered --align none --per_layer_vectors --per_layer_suffix alllayer --scale_mode setpoint --hook_phase both --conditions same,cross --alphas_gen 1.0,2.0" ;;
  esac
}
arm_tag () {
  case "$1" in
    ec_actadd) echo "ec_raw_nr_L${TL}_sem200" ;; tp_actadd) echo "tp_raw_nr_L${TL}_sem200" ;;
    tp_proc20) echo "tp_proc20_nr_L${TL}_sem200" ;; setpoint) echo "ec_raw_sp_both_gain1_2_L${TL}_sem200" ;;
  esac
}

# run-tag suffix of a target: the language code, en2en for English to English
lang_tag () { [ "$1" = en ] && echo en2en || echo "$1"; }

for ARM in $ARMS; do
  for L in $TARGETS; do
    echo "== [$(date '+%F %T')] $FAMILY/$SCALE $ARM en->$L (L$TL, inject $INJ, $DTYPE)"
    "$PY" scripts/followup/07_steering_causal.py \
      --family "$FAMILY" --scale "$SCALE" --variant instruct --model_dtype "$DTYPE" \
      --source en --targets "$L" --emotions happy,loving,sad,angry \
      --target_layer "$TL" --inject_layers "$INJ" \
      --n_prompts 100 --max_new_tokens 256 \
      --clean_seed_dir data/steering_seeds_semantic200 \
      --readout generation --run_tag "$(arm_tag "$ARM")_$(lang_tag "$L")" --score_batch_size 2 \
      $(arm_args "$ARM") || echo "!! FAILED $ARM $L"
  done
done
