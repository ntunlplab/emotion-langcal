#!/usr/bin/env bash
# Cross-lingual linear probes (Section 4) for one reader model: 14 training languages x
# 14 test languages x every layer, direct transfer (--center none) and LangCal
# (--center language_mean). CPU; shards over all cores.
#
#   bash scripts/run_probing.sh <family> <scale>
#     -> outputs/cross_language/<tag>/probing/results_layerwise.csv (+ confusion matrices,
#        saved probes used by the BRIGHTER analysis)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
FAMILY="${1:?usage: run_probing.sh <family> <scale>}"; SCALE="${2:?}"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" scripts/run_probe_parallel.py --family "$FAMILY" --scale "$SCALE" --variant instruct \
  --languages en,zh,ko,ja,fr,de,pt,es,ar,it,nl,sw,yo,ps \
  --center none,language_mean --outputs_dir outputs ${MAX_PROCS:+--max_procs "$MAX_PROCS"}
