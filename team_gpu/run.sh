#!/usr/bin/env bash
# Usage: bash team_gpu/run.sh smoke|updated|paper|updated-lowmem|paper-lowmem|teacher-only|ablation-1|ablation-3|calibration
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p team_gpu/logs
if [[ $# -ne 1 ]]; then
  echo 'Usage: bash team_gpu/run.sh smoke|updated|paper|updated-lowmem|paper-lowmem|teacher-only|ablation-1|ablation-3|calibration'
  exit 2
fi
MODE="$1"
case "$MODE" in
  smoke) PRESET=team-gpu-smoke; ACTION=full;;
  updated) PRESET=team-gpu-updated; ACTION=full;;
  paper) PRESET=team-gpu-paper; ACTION=full;;
  updated-lowmem) PRESET=team-gpu-updated-lowmem; ACTION=full;;
  paper-lowmem) PRESET=team-gpu-paper-lowmem; ACTION=full;;
  teacher-only) PRESET=team-gpu-teacher-only; ACTION=teacher;;
  ablation-1) PRESET=team-gpu-ablation; ACTION=ablation; SEEDS=1;;
  ablation-3) PRESET=team-gpu-ablation; ACTION=ablation; SEEDS=3;;
  calibration) PRESET=team-gpu-ablation; ACTION=calibration;;
  *) echo "Unknown MODE: $MODE"; exit 2;;
esac
# Ablation requires the Teacher checkpoint from the UPDATED Full QAD run.
# If only the low-memory run finished, select its matching Teacher automatically.
if [[ "$ACTION" == ablation || "$ACTION" == calibration ]]; then
  if [[ -f models/team_gpu_updated/bu_net.h5 ]]; then
    PRESET=team-gpu-ablation
  elif [[ -f models/team_gpu_updated_lowmem/bu_net.h5 ]]; then
    PRESET=team-gpu-ablation-lowmem
  else
    echo 'STOP: no Updated Teacher found; finish updated or updated-lowmem first.'
    exit 2
  fi
fi
CHECK=(python team_gpu/check_setup.py --preset "$PRESET" --require-gpu --require-data)
if [[ "$ACTION" == full || "$ACTION" == teacher ]]; then
  CHECK+=(--require-free-models)
fi
if [[ "$ACTION" == ablation ]]; then
  CHECK+=(--require-teacher)
  if [[ -e results/experiments/ablation_qad ]]; then
    echo 'STOP: results/experiments/ablation_qad exists. Archive it manually or use a clean working copy to avoid overwrites.'
    exit 2
  fi
fi
if [[ "$ACTION" == calibration ]]; then
  CHECK+=(--require-teacher)
  if [[ ! -f results/experiments/ablation_qad/summary.json ]]; then
    echo 'STOP: first finish ablation_qad; its student models are required.'
    exit 2
  fi
  if [[ -e results/experiments/ablation_calibration ]]; then
    echo 'STOP: calibration output exists; archive it manually before rerunning.'
    exit 2
  fi
fi
"${CHECK[@]}"
LOG="team_gpu/logs/${MODE}_$(date +%Y%m%d_%H%M%S).log"
echo "Starting $MODE at $(date -Iseconds) ; log: $LOG"
case "$ACTION" in
  full) python -u scripts/train.py --preset "$PRESET" 2>&1 | tee "$LOG";;
  teacher) python -u scripts/train.py --no-distill --model bu_net --preset "$PRESET" 2>&1 | tee "$LOG";;
  ablation) python -u experiments/ablation_qad.py --preset "$PRESET" --seeds "$SEEDS" 2>&1 | tee "$LOG";;
  calibration) python -u experiments/ablation_calibration.py --preset "$PRESET" 2>&1 | tee "$LOG";;
esac
echo "DONE $MODE ; log: $LOG"
