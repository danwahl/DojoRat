#!/usr/bin/env bash
# Run the benchmark (a cell for each task under each condition), up to N cells at a time, all within one
# API budget: each cell may spend whatever was unspent when it started, and every running cell stops at
# the next 30 s check after the total reaches the budget. Each cell's run id is NAME-TASK-cN, and cells
# go task by task, every condition of a task before the next task. A cell is done once RoboDojo has
# recorded each of its layouts cleanly; a rerun with the same arguments goes on from the first layout it
# has not, and everything a cell's run dir holds counts against the budget, set-aside episodes included.
# --provider is anthropic or openrouter, --model the provider's model id, and --conditions and --tasks are
# comma lists that default to all of them.
set -euo pipefail
usage="usage: run_bench.sh --name NAME --provider anthropic|openrouter --model ID --budget USD --jobs N [--conditions 0,1,...] [--tasks T,...]"
name='' provider='' model='' budget='' jobs='' conditions=0,1,2,3,4,5 tasks=stack_blocks,stack_bowls,push_T,align_blocks,plug_in_charger
while (( $# )); do
  case $1 in
    --name|--provider|--model|--budget|--conditions|--tasks|--jobs) (( $# >= 2 )) || { echo "${usage}" >&2; exit 2; } ;;&
    --name) name=$2 ;;
    --budget) budget=$2 ;;
    --provider) provider=$2 ;;
    --model) model=$2 ;;
    --conditions) conditions=$2 ;;
    --tasks) tasks=$2 ;;
    --jobs) jobs=$2 ;;
    *) echo "${usage}" >&2; exit 2 ;;
  esac
  shift 2
done
[[ -n "${name}" && -n "${model}" && "${budget}" =~ ^[0-9]+(\.[0-9]+)?$ && "${jobs}" =~ ^[1-9][0-9]*$ ]] || { echo "${usage}" >&2; exit 2; }
# RoboProbe's planner for the provider gives the API style, key and timeout; L3_INSPECT_MODEL replaces its model.
case ${provider} in
  anthropic) planner=claude_opus base_url=https://api.anthropic.com ;;
  openrouter) planner=deepseek_flash base_url=https://openrouter.ai/api/v1 ;;
  *) echo "${usage}" >&2; exit 2 ;;
esac
bin=$(dirname "$0")
. "${bin}/env.sh"
export L3_INSPECT_PLANNER=${planner} L3_INSPECT_MODEL=${model} L3_INSPECT_BASE_URL=${base_url}
# The benchmark keeps every image in the model's history unless told otherwise.
export L3_INSPECT_KEEP_ALL_IMAGES=${L3_INSPECT_KEEP_ALL_IMAGES:-1}
# RoboDojo ends an episode the moment its checks pass, so a done nearly always scores a failure:
# it lets the model stop an episode it wrongly thinks finished, with a summary, rather than idle.
# The call cap is 100 in place of RoboProbe's 170: RoboProbe's GPT-6 Astra runs averaged 31 to 74
# calls an episode on these tasks, and 12 of its 250 episodes ran into the 170.
export L3_INSPECT_ALLOW_DONE=${L3_INSPECT_ALLOW_DONE:-1}
export L3_INSPECT_MAX_LLM_CALLS=${L3_INSPECT_MAX_LLM_CALLS:-100}
IFS=, read -ra conditions <<<"${conditions}"
IFS=, read -ra tasks <<<"${tasks}"

cells=()
for t in "${tasks[@]}"; do
  for c in "${conditions[@]}"; do cells+=("${t} ${c} ${name}-${t}-c${c}"); done
done

spent() {
  local cell dirs=()
  for cell in "${cells[@]}"; do dirs+=("${DOJORAT_DATA}/runs/${cell##* }"); done
  python3 -I "${bin}/spend.py" "${dirs[@]}"
}
left() { python3 -I -c 'import sys; print(f"{float(sys.argv[1]) - float(sys.argv[2]):.4f}")' "${budget}" "$(spent)"; }
none_left() { python3 -I -c 'import sys; sys.exit(float(sys.argv[1]) > 0)' "$1"; }

# Whether the cell has nothing left to run (resume_cell.py); exits the bench if that cannot be read.
recorded() {
  local layouts todo
  layouts=$(python3 -I -c 'import csv, sys; print(",".join(r["layout"] for r in csv.DictReader(open(sys.argv[2]))
if r["task"] == sys.argv[1]))' "$1" "${bin}/../bench/layouts.csv")
  todo=$(python3 -I "${bin}/resume_cell.py" --check "${DOJORAT_DATA}/runs/$2" "${DOJORAT_DATA}/eval_result" \
    "$1_rat" "${layouts}") || { echo "[bench] cannot read $2's progress" >&2; exit 1; }
  [[ -z "${todo}" ]]
}

# timeout runs its cell in a process group of its own, which Ctrl-C and a TERM to this script do not
# reach; pass them on however this script ends, so each run_episode.sh's trap removes its container.
declare -A running=()  # keyed by each cell's timeout pid, also its process group id; value: the run id
stop_all() {
  local p
  for p in "${!running[@]}"; do kill -TERM -- -"${p}" 2>/dev/null || true; done
  for p in "${!running[@]}"; do wait "${p}" 2>/dev/null || true; done
}
trap stop_all EXIT
trap 'exit 130' INT TERM HUP

# Collect the cells that have ended. A cell stopped at its cap means the budget is spent.
reap() {
  local p rc
  for p in "${!running[@]}"; do
    ! kill -0 "${p}" 2>/dev/null || continue
    rc=0; wait "${p}" || rc=$?
    case ${rc} in
      0) ;;
      3) echo "[bench] budget spent during ${running[${p}]}; stopping"; unset "running[${p}]"; exit 3 ;;
      *) echo "[bench] ${running[${p}]} exited ${rc}; going on" ;;
    esac
    unset "running[${p}]"
  done
  return 0
}

# Wait until fewer than $1 cells run, stopping them all if the budget runs out meanwhile.
wait_below() {
  while reap; (( ${#running[@]} >= $1 )); do
    if none_left "$(left)"; then echo "[bench] budget spent; stopping"; exit 3; fi
    sleep 30 & wait $!  # wait, unlike sleep, lets the trap run at once
  done
}

for cell in "${cells[@]}"; do
  read -r t c run_id <<<"${cell}"
  if recorded "${t}" "${run_id}"; then
    echo "[bench] ${run_id} recorded; skipping"
    continue
  fi
  wait_below "${jobs}"
  left=$(left)
  if none_left "${left}"; then
    echo "[bench] budget spent; stopping before ${run_id}"
    exit 3
  fi
  echo "[bench] ${run_id} with \$${left} left"
  # A raising reset hangs Isaac instead of exiting, so each cell gets a time limit, its retries included:
  # four hours, enough for four episodes of 100 calls at a slow model's pace.
  timeout -k 120 14400 bash "${bin}/run_cell.sh" "${t}" "${c}" "${run_id}" "${left}" &
  running[$!]=${run_id}
  # Two Isaac processes starting at once can fail to create the sim, so the next cell starts later.
  (( jobs == 1 )) || { sleep 120 & wait $!; }
done
wait_below 1
echo "[bench] done, \$$(spent) of \$${budget}"
