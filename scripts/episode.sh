#!/usr/bin/env bash
# Inside dojorat:local: one RoboProbe L3 Inspect EEF episode.
# Usage: episode.sh TASK LAYOUT RUN_ID
set -euo pipefail
task=$1 layout=$2 run_id=$3
export ROBODOJO_ROOT=/workspace/RoboDojo
export L3_INSPECT_PLANNER="${L3_INSPECT_PLANNER:-deepseek_flash}"
export L3_INSPECT_BASE_URL="${L3_INSPECT_BASE_URL:-https://openrouter.ai/api/v1}"
export ROBODOJO_RUN_ID="${run_id}"
export L3_INSPECT_TRACE_DIR="/out/${run_id}/trace"
mkdir -p "${L3_INSPECT_TRACE_DIR}"
cd /workspace/RoboDojo/XPolicyLab
[[ -n "${EPISODE_TRACE:-}" ]] && { set -x; export SHELLOPTS; }
bash policy/RoboDojo_Agent_L3_Inspect_EEF/run_fixed_layout.sh "${layout}" 0 "${task}" uv
