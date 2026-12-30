#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Ministral-3-14B emotion-specificity steering (Appendix I.4, Table 30).
#
# E1  all 20 emotions, Raw (topic_paired) and LangCal (emotion_centered), en->en and
#     en->{zh,fr,ar}: is control emotion-specific beyond the four emotions of Table 2,
#     and how far down the near-synonym pairs does it reach?
# E2  alternative directions, en->en and en->zh: the common component alone, the valence
#     axis alone (PC1 of the LangCal inventory), LangCal with valence removed, pairwise
#     contrasts of near-synonym emotions, and random directions.
#
# Everything else is the alpha = 0.1 protocol of the main steering runs (inject
# L24-26, read-out L27, 100 semantic200 openings, 256 new tokens, norm_relative, cross
# condition). The judge always chooses among the 20 core emotions (--judge_emotions),
# so every run of this experiment is read through the same question.
#
# Prerequisite (CPU, once):
#   python scripts/followup/_build_specificity_vectors.py --languages en,zh,fr,ar
#
# One worker per GPU; workers on any host claim jobs from a shared NFS queue (mkdir is
# atomic on NFS), exactly as scripts/followup/run_alpha_ablation.sh does:
#
#   bash scripts/followup/run_specificity.sh <gpu index in nvidia-smi order> [e1|e2|all]
#
# As in the alpha ablation: float16, and the alpha = 0
# baseline generations are copied from the alpha = 0.1 runs so they are shared with
# Table 2 (they are judged again here, against the 20 labels).
#
# Generation only. Judge through a bundle, which reads each run's judge_emotions.json
# (run_steer_judge.sh covers only the four arms of Table 2):
#
#   python scripts/followup/_build_judge_ceiling_inputs.py      # judge-ceiling pseudo runs
#   python scripts/pack_judge_bundle.py \
#       --run_glob "Ministral-3-14B-Instruct-2512-BF16/steering_generation_spec_*"
#   # run the bundle (README.md inside it), then
#   python scripts/import_judge_bundle.py --results <unpacked results dir>
#   python scripts/followup/specificity_emo20_report.py
#
# Resumable. A failed job leaves <claim>/failed and is not retried; delete the claim
# directory to requeue. The en2en baselines are copied from ec_raw_nr_L27_sem200_en2en,
# which TARGETS=en bash scripts/run_steer_gen.sh ministral large 27 produces.
# ---------------------------------------------------------------------------
set -u
GPU="${1:?usage: bash scripts/followup/run_specificity.sh <gpu index> [e1|e2|all]}"
PART="${2:-all}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PYTHON:-python}"
CLAIMS="$REPO/outputs/_specificity_claims"
LOGDIR="$REPO/logs/specificity"
HOST=$(hostname)
mkdir -p "$CLAIMS" "$LOGDIR"
cd "$REPO"

export PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${OMP_NUM_THREADS:-4}"
unset EMOTION_OUTPUTS_DIR

PAIRED=anxious,nervous,angry,hostile,blissful,happy,brooding,gloomy,grateful,loving,afraid,desperate

# job = <name>:<vector_method>:<lang>:<emotions>:<conditions>
JOBS=()
if [ "$PART" = e1 ] || [ "$PART" = all ]; then
  for L in en zh fr ar; do
    JOBS+=("ec_emo20:emotion_centered:$L:core20:cross" "tp_emo20:topic_paired:$L:core20:cross")
  done
fi
if [ "$PART" = e2 ] || [ "$PART" = all ]; then
  for L in en zh; do
    JOBS+=("common:common_only:$L:happy:cross"            # one direction, no emotion identity
           "valence:valence_pc1:$L:happy,sad:cross"       # +PC1 and -PC1
           "random:emotion_centered:$L:happy:cross,random"
           "pair:pair_contrast:$L:$PAIRED:cross"
           "valresid:ec_valresid:$L:core20:cross")
  done
fi

run_job () {
  local name=$1 method=$2 L=$3 emos=$4 conds=$5 src dst
  if [ "$L" = en ]; then src="ec_raw_nr_L27_sem200_en2en"; else src="ec_raw_nr_L27_sem200_$L"; fi
  dst="spec_${name}_nr_L27_sem200_$L"
  "$PY" scripts/followup/_copy_baseline_rows.py --language "$L" --src_run_tag "$src" --dst_run_tag "$dst" \
      --n_prompts 100 --clean_seed_dir data/steering_seeds_semantic200 || echo "   (baseline copy skipped: $?)"
  "$PY" scripts/followup/07_steering_causal.py --family ministral --scale large --variant instruct \
      --source en --targets "$L" --emotions "$emos" --judge_emotions core20 \
      --vector_method "$method" --align none \
      --scale_mode norm_relative --target_layer 27 --inject_layers 24,25,26 \
      --alphas_gen 0.1 --conditions "$conds" --n_prompts 100 --max_new_tokens 256 \
      --clean_seed_dir data/steering_seeds_semantic200 --readout generation \
      --run_tag "$dst" --model_dtype float16 --score_batch_size 2
}

for job in "${JOBS[@]}"; do
  IFS=: read -r name method L emos conds <<< "$job"
  key="${name}_${L}"
  mkdir "$CLAIMS/$key" 2>/dev/null || continue
  echo "$HOST gpu$GPU $(date '+%F %T')" > "$CLAIMS/$key/owner"
  echo "==== [$(date '+%F %T')] $HOST gpu$GPU START $key"
  t0=$(date +%s)
  if run_job "$name" "$method" "$L" "$emos" "$conds" >> "$LOGDIR/${key}.log" 2>&1; then
    echo "$(( $(date +%s) - t0 ))" > "$CLAIMS/$key/done"
    echo "==== [$(date '+%F %T')] $HOST gpu$GPU DONE  $key ($(( ($(date +%s) - t0) / 60 )) min)"
  else
    echo "exit $?" > "$CLAIMS/$key/failed"
    echo "==== [$(date '+%F %T')] $HOST gpu$GPU FAIL  $key (see $LOGDIR/${key}.log)"
  fi
done
echo "==== [$(date '+%F %T')] $HOST gpu$GPU queue empty"
