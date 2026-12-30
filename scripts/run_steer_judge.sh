#!/usr/bin/env bash
# Judge the steering generations of scripts/run_steer_gen.sh with gpt-oss-120b
# (config/models.yaml `api`, temperature 0) on an OpenAI-compatible endpoint.
#
#   NVAPI_KEY=... bash scripts/run_steer_judge.sh <family> <scale> <target_layer>
#
# Writes judged.jsonl next to each run's generations (generations.scored.jsonl, or
# generations.jsonl when only that exists). The judge scores only the largest alpha of a
# run, so the closed-loop arm is judged in two passes (gain 1, then gains 1 and 2); both
# append to judged.jsonl. Rerunning only judges rows without a verdict: rows whose call
# failed or whose reply could not be parsed are judged again.
# The endpoint is config/models.yaml `api.base_url` (NVIDIA NIM, which no longer serves
# gpt-oss-120b); point it at any OpenAI-compatible server of the same model. To judge with
# a self-hosted copy without a key, or runs outside these four arms (alpha ablation,
# 20-emotion experiment), use scripts/pack_judge_bundle.py and scripts/import_judge_bundle.py.
# TARGETS=en judges the English-to-English runs (..._en2en).
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
FAMILY="${1:?usage: run_steer_judge.sh <family> <scale> <target_layer>}"; SCALE="${2:?}"; TL="${3:?}"
TARGETS="${TARGETS:-zh ko ja fr de pt es ar it nl sw yo ps}"
ARMS="${ARMS:-ec_actadd tp_actadd tp_proc20 setpoint}"
INJ="$((TL-3)),$((TL-2)),$((TL-1))"
: "${NVAPI_KEY:?set NVAPI_KEY}"
export PYTHONNOUSERSITE=1

arm_args () {
  case "$1" in
    ec_actadd) echo "--vector_method emotion_centered --align none --scale_mode norm_relative --conditions same,cross,opposite" ;;
    tp_actadd) echo "--vector_method topic_paired --align none --scale_mode norm_relative --conditions same,cross,opposite" ;;
    tp_proc20) echo "--vector_method topic_paired --align procrustes_span --align_fit all --scale_mode norm_relative --conditions same,cross,opposite" ;;
    setpoint)  echo "--vector_method emotion_centered --align none --per_layer_vectors --per_layer_suffix alllayer --scale_mode setpoint --hook_phase both --conditions same,cross" ;;
  esac
}
arm_tag () {
  case "$1" in
    ec_actadd) echo "ec_raw_nr_L${TL}_sem200" ;; tp_actadd) echo "tp_raw_nr_L${TL}_sem200" ;;
    tp_proc20) echo "tp_proc20_nr_L${TL}_sem200" ;; setpoint) echo "ec_raw_sp_both_gain1_2_L${TL}_sem200" ;;
  esac
}

lang_tag () { [ "$1" = en ] && echo en2en || echo "$1"; }

for ARM in $ARMS; do
  case "$ARM" in setpoint) PASSES="1.0 1.0,2.0" ;; *) PASSES="0.1" ;; esac
  for L in $TARGETS; do
    for A in $PASSES; do
      echo "== [$(date '+%F %T')] judge $ARM en->$L (alphas $A)"
      "$PY" scripts/followup/07_steering_causal.py \
        --family "$FAMILY" --scale "$SCALE" --variant instruct \
        --source en --targets "$L" --emotions happy,loving,sad,angry \
        --target_layer "$TL" --inject_layers "$INJ" \
        --n_prompts 100 --max_new_tokens 256 \
        --clean_seed_dir data/steering_seeds_semantic200 \
        --readout generation --run_tag "$(arm_tag "$ARM")_$(lang_tag "$L")" --alphas_gen "$A" \
        $(arm_args "$ARM") --judge_only || echo "!! FAILED $ARM $L"
    done
  done
done
