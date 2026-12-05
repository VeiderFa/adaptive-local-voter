#!/usr/bin/env bash
# Full regeneration with crash-safe checkpoints.
#
# Results are checkpointed per (strategy, k, homo) under
#   data/Sweep_<NET>_Undirected_Magnetization/checkpoints/
# Re-running this script resumes from the checkpoints (resume=True default),
# so an interrupted run only redoes the cell that was in flight.
#
# Usage:
#   bash scripts/run_full_regen.sh
#   PY=/path/to/python JOBS=11 bash scripts/run_full_regen.sh
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
PY="${PY:-/home/beany/miniconda3/envs/margaret/bin/python}"
JOBS="${JOBS:-11}"

mkdir -p data

run () {
  local net="$1"; local out="$2"; shift 2
  mkdir -p "$out"
  echo "===== $net start $(date -Is) ====="
  "$PY" scripts/run_sweep.py --graph-type "$net" --out "$out" \
      --n-jobs "$JOBS" --alpha 1.0 "$@"
  echo "===== $net done  $(date -Is) ====="
}

echo "##### FULL REGEN start $(date -Is) #####"
run ER data/Sweep_ER_Undirected_Magnetization
run WS data/Sweep_WS_Undirected_Magnetization --homo-list 1.0 0.9 0.7 0.5
run BA data/Sweep_BA_Undirected_Magnetization
echo "##### FULL REGEN ALL DONE $(date -Is) #####"
