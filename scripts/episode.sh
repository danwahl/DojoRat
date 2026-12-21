#!/usr/bin/env bash
# Inside dojorat:local: a cell's RoboProbe L3 Inspect EEF episodes.
# Usage: episode.sh TASK LAYOUTS RUN_ID
set -euo pipefail
task=$1 layouts=$2 run_id=$3
export ROBODOJO_ROOT=/workspace/RoboDojo
export L3_INSPECT_PLANNER="${L3_INSPECT_PLANNER:-deepseek_flash}"
case "${L3_INSPECT_PLANNER}" in
  claude_*) base_url=https://api.anthropic.com ;;
  *) base_url=https://openrouter.ai/api/v1 ;;
esac
export L3_INSPECT_BASE_URL="${L3_INSPECT_BASE_URL:-${base_url}}"
export ROBODOJO_RUN_ID="${run_id}"
export L3_INSPECT_TRACE_DIR="/out/${run_id}/trace"
mkdir -p "${L3_INSPECT_TRACE_DIR}"
# A run id already under way goes on with the layouts left to run (resume_cell.py).
layouts=$(python3 -I /dojorat-scripts/resume_cell.py "/out/${run_id}" /workspace/RoboDojo/eval_result "${task}" "${layouts}")
[[ -n "${layouts}" ]] || { echo "[resume] ${run_id}: nothing left to run"; exit 0; }
cd /workspace/RoboDojo/XPolicyLab
[[ -n "${EPISODE_TRACE:-}" ]] && { set -x; export SHELLOPTS; }
bash policy/RoboDojo_Agent_L3_Inspect_EEF/run_fixed_layout.sh "${layouts}" 0 "${task}" uv
