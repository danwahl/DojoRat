#!/usr/bin/env bash
# Preview a rat task with the arms held still: no LLM calls, 200 env steps (the rat's walk).
# Usage: preview_rat.sh TASK LAYOUT RUN_ID [RAT_RECORD frames, default 600; 0 records none]
# RAT_WALK and the other RAT_* settings pass through. The follow camera's frames land in
# runs/RUN_ID/follow/, the eval's camera videos in eval_result/.
set -euo pipefail
export L3_INSPECT_DEFER_LLM_UNTIL_ENV_STEP=200 L3_INSPECT_DEFER_LLM_TASKS="$1"
export L3_INSPECT_DEFER_LLM_SAMPLE_EVERY_ENV_STEP=0 RAT_STEP_LIM=200
if [[ "${4:-600}" != 0 ]]; then export RAT_RECORD="${4:-600}" RAT_RECORD_DIR="/out/$3/follow"; fi
exec bash "$(dirname "$0")/run_episode.sh" "$1" "$2" "$3"
