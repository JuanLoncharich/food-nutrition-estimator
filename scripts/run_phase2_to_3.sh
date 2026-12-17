#!/usr/bin/env bash
# Finish Phase 2 and run Phase 3 unattended. Every step is resumable, so re-running is safe.
#
#   bash scripts/run_phase2_to_3.sh [PID_TO_WAIT_FOR]
#
# 1. (optional) wait for an already-running sweep process to exit
# 2. LR sweep + seeds (no-op for finished runs)
# 3. BCE winner -> ASL ablation with 3 seeds
# 4. Model A report, overall winner (mean val mAP of 3 seeds)
# 5. Model B inputs (tokens, thresholds, probs) -> Optuna (60 trials) -> final runs + report
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -n "${1:-}" ]]; then
  echo "[$(date +%T)] waiting for PID $1"
  while kill -0 "$1" 2>/dev/null; do sleep 30; done
fi

step() { echo; echo "[$(date +%T)] === $*"; }

step "Phase 2: LR sweep + seeds"
uv run scripts/sweep_model_a.py lr
uv run scripts/sweep_model_a.py seeds

step "Phase 2: ASL ablation"
WIN=$(uv run scripts/select_model_a.py --bce-only)
echo "BCE winner: $WIN"
uv run scripts/sweep_model_a.py asl --backbone "$WIN"

step "Phase 2: report + selection"
uv run scripts/compare_model_a.py > /dev/null
uv run scripts/select_model_a.py

step "Phase 3: Model B inputs"
uv run scripts/prepare_model_b.py

step "Phase 3: Optuna"
uv run scripts/optuna_model_b.py --n-trials 60

step "Phase 3: final runs"
uv run scripts/final_model_b.py

step "done"
