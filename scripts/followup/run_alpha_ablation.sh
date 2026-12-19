#!/usr/bin/env bash
# Injection-strength ablation of Ministral-3 14B (Section 5.3, Table 3; App. H.2): Raw
# (topic_paired) and LangCal (emotion_centered) English directions at alpha 0.05 / 0.2 /
# 0.3, cross condition only, the 12 gated targets. Everything else follows the alpha = 0.1
# runs of scripts/run_steer_gen.sh (inject L24-26, target layer 27, 100 openings,
# 256 new tokens). GPU.
#
#   bash scripts/followup/run_alpha_ablation.sh
#
# These runs used float16; the anchor jobs (alpha = 0.1 in float16, zh and fr, both arms)
# measure what the dtype alone moves. The alpha = 0 baseline rows are copied from the
# alpha = 0.1 runs (_copy_baseline_rows.py), so every alpha shares one no-intervention
# reference. Generation only; judge the *_alphaabl_* and *_a010fp16_* runs afterwards,
# then run scripts/followup/alpha_ablation_report.py.
set -u
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python}"
LANGS="${LANGS:-zh ko ja fr de pt es ar it nl sw ps}"
export PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false

run_job () {
  local arm=$1 L=$2 alphas=$3 suf=$4 method emos src dst
  if [ "$arm" = ec ]; then method=emotion_centered; emos=happy,loving,sad,angry
  else method=topic_paired; emos=happy,sad,angry,loving; fi
  src="${arm}_raw_nr_L27_sem200_$L"
  dst="${arm}_raw_nr_L27_sem200_${suf}_$L"
  "$PY" scripts/followup/_copy_baseline_rows.py --language "$L" --src_run_tag "$src" --dst_run_tag "$dst" \
      --n_prompts 100 --clean_seed_dir data/steering_seeds_semantic200 || echo "   (baseline copy skipped: $?)"
  "$PY" scripts/followup/07_steering_causal.py --family ministral --scale large --variant instruct \
      --source en --targets "$L" --emotions "$emos" --vector_method "$method" --align none \
      --scale_mode norm_relative --target_layer 27 --inject_layers 24,25,26 \
      --alphas_gen "$alphas" --conditions cross --n_prompts 100 --max_new_tokens 256 \
      --clean_seed_dir data/steering_seeds_semantic200 --readout generation \
      --run_tag "$dst" --model_dtype float16 --score_batch_size 2
}

for L in $LANGS; do
  for arm in ec tp; do run_job "$arm" "$L" 0.05,0.2,0.3 alphaabl || echo "!! FAILED $arm $L"; done
done
for L in zh fr; do
  for arm in ec tp; do run_job "$arm" "$L" 0.1 a010fp16 || echo "!! FAILED $arm $L anchor"; done
done
