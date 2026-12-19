#!/usr/bin/env bash
# Steering prerequisites for one model. CPU only (no model weights loaded).
#
#   bash scripts/run_steer_prep.sh <family> <scale> <n_layers>
#
# Produces, for all 14 languages (en is the source and needs them too):
#   emotion_vectors.emotion_centered.trainonly[.alllayer].pkl   <- 03
#   instruments/{probe.joblib,probe_standardizer.npz,centroids.npz}  <- 05_validation
#   instruments/centroids_by_layer.npz                          <- _compute_layer_setpoints
# topic_paired vectors are only built when .tp activations exist.
# Needs the activations of scripts/run_extract.sh (with --tp for the topic-paired arms).
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
FE="$REPO"
PY="${PYTHON:-python}"
LANGS="${LANGS:-en zh ko ja fr de pt es ar it nl sw yo ps}"
LANG_CSV=$(echo $LANGS | tr ' ' ',')
FAMILY="${1:?usage: run_steer_prep.sh <family> <scale> <n_layers>}"
SCALE="${2:?}"; NLAYERS="${3:?}"

export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
unset EMOTION_OUTPUTS_DIR

TAG=$($PY -c "
import sys; sys.path.insert(0,'$REPO')
from src.common import resolve_model_id, short_model_tag
print(short_model_tag(resolve_model_id('$SCALE','instruct','$FAMILY')['hf_id']))")
echo "===== [$(date)] steer prep: $FAMILY/$SCALE ($TAG) ====="

# ---- 1. vectors ----
for L in $LANGS; do
  VD="$REPO/outputs/$L/vectors/$TAG"; AD="$REPO/outputs/$L/activations/$TAG"
  [ -f "$AD/activations.train.npy" ] || { echo "  [$L] no activations, skip"; continue; }
  if [ ! -f "$VD/emotion_vectors.emotion_centered.trainonly.alllayer.pkl" ]; then
    echo "  [$L] emotion_centered"
    nice -n 5 env -C "$FE" $PY scripts/followup/03_compute_vectors.py \
      --family "$FAMILY" --scale "$SCALE" --variant instruct --language "$L" \
      --splits train --methods emotion_centered \
      --store_all_layers --vector_suffix alllayer --skip_logit_lens \
      || echo "  !! ec failed $L"
  fi
  if [ -f "$AD/activations.train.tp.npy" ] && \
     [ ! -f "$VD/emotion_vectors.topic_paired.trainonly.alllayer.pkl" ]; then
    echo "  [$L] topic_paired"
    nice -n 5 env -C "$FE" $PY scripts/followup/03_compute_vectors.py \
      --family "$FAMILY" --scale "$SCALE" --variant instruct --language "$L" \
      --splits train --methods topic_paired --activation_suffix tp \
      --store_all_layers --vector_suffix alllayer --skip_logit_lens \
      || echo "  !! tp failed $L"
  fi
  for M in emotion_centered topic_paired; do
    S="$VD/emotion_vectors.$M.trainonly.alllayer.pkl"; D="$VD/emotion_vectors.$M.trainonly.pkl"
    [ -f "$S" ] && [ ! -f "$D" ] && cp -p "$S" "$D"
  done
done

# ---- 2. instruments (probe / standardizer / centroids) ----
echo "===== [$(date)] $TAG instruments ====="
nice -n 5 env -C "$FE" $PY scripts/followup/05_validation.py \
  --family "$FAMILY" --scale "$SCALE" --variant instruct \
  --languages "$LANG_CSV" --instruments_only --vector_method emotion_centered \
  || echo "!! 05_validation failed"

# ---- 3. per-layer centroids (SETPOINT arm only) ----
for L in $LANGS; do
  [ -f "$REPO/outputs/$L/instruments/$TAG/centroids_by_layer.npz" ] && continue
  [ -f "$REPO/outputs/$L/vectors/$TAG/emotion_vectors.emotion_centered.trainonly.alllayer.pkl" ] || continue
  echo "  [$L] setpoints"
  nice -n 5 env -C "$FE" $PY scripts/followup/_compute_layer_setpoints.py \
    --language "$L" --family "$FAMILY" --scale "$SCALE" --variant instruct \
    --emotions happy,loving,sad,angry >/dev/null 2>&1 || echo "  !! setpoints failed $L"
done

# ---- 4. report readiness + the layer choice ----
echo "===== [$(date)] $TAG readiness ====="
LAYER_OUT=$(env -C "$REPO" $PY scripts/_pick_target_layer.py "$TAG" --n-layers "$NLAYERS" 2>&1) || true
echo "  target-layer pick: $LAYER_OUT"
ready=0
for L in $LANGS; do
  I="$REPO/outputs/$L/instruments/$TAG"; V="$REPO/outputs/$L/vectors/$TAG"
  [ -f "$I/probe.joblib" ] && [ -f "$I/centroids.npz" ] && \
  [ -f "$V/emotion_vectors.emotion_centered.trainonly.pkl" ] && ready=$((ready+1))
done
echo "  EC-ready languages: $ready/14"
echo "===== [$(date)] steer prep DONE $TAG ====="
