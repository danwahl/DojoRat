#!/usr/bin/env bash
# Run the benchmark (a cell for each task under each condition) one cell at a time, all within one
# API budget: each cell gets what earlier ones left, so at most one episode, the last, is cut short.
# Each cell's run id is NAME-TASK-cN, and cells go task by task, every condition of a task before
# the next task. A cell already under DOJORAT_DATA/runs counts as done, however far it got, and its
# spend counts against the budget; a rerun with the same arguments goes on from the next cell.
# Usage: run_bench.sh NAME BUDGET_USD CONDITIONS [TASKS]  (comma lists; TASKS defaults to all five)
set -euo pipefail
usage="usage: run_bench.sh NAME BUDGET_USD CONDITIONS [TASKS]"
name=${1:?$usage} budget=${2:?$usage}
bin=$(dirname "$0")
. "${bin}/env.sh"
# The benchmark keeps every image in the model's history unless told otherwise.
export L3_INSPECT_KEEP_ALL_IMAGES=${L3_INSPECT_KEEP_ALL_IMAGES:-1}
# RoboDojo ends an episode the moment its checks pass, so a done nearly always scores a failure:
# it lets the model stop an episode it wrongly thinks finished, with a summary, rather than idle.
# The call cap is 100 in place of RoboProbe's 170: RoboProbe's GPT-6 Astra runs averaged 31 to 74
# calls an episode on these tasks, and 12 of its 250 episodes ran into the 170.
export L3_INSPECT_ALLOW_DONE=${L3_INSPECT_ALLOW_DONE:-1}
export L3_INSPECT_MAX_LLM_CALLS=${L3_INSPECT_MAX_LLM_CALLS:-100}
IFS=, read -ra conditions <<<"${3:?$usage}"
IFS=, read -ra tasks <<<"${4:-stack_blocks,stack_bowls,push_T,align_blocks,plug_in_charger}"

spent() {
  local total=0 c t
  for c in "${conditions[@]}"; do
    for t in "${tasks[@]}"; do
      total=$(python3 -I -c 'import sys; print(float(sys.argv[1]) + float(sys.argv[2]))' "${total}" \
        "$(python3 -I "${bin}/spend.py" "${DOJORAT_DATA}/runs/${name}-${t}-c${c}/trace" 2>/dev/null || echo 0)")
    done
  done
  echo "${total}"
}

# timeout runs its task in a process group of its own, which Ctrl-C and a TERM to this script do
# not reach; pass them on, so run_episode.sh's trap removes the container.
tpid=
trap '[[ -z "${tpid}" ]] || kill -TERM -- -"${tpid}" 2>/dev/null; exit 130' INT TERM

for t in "${tasks[@]}"; do
  for c in "${conditions[@]}"; do
    run_id="${name}-${t}-c${c}"
    if [[ -e "${DOJORAT_DATA}/runs/${run_id}" ]]; then
      echo "[bench] ${run_id} exists; skipping"
      continue
    fi
    left=$(python3 -I -c 'import sys; print(f"{float(sys.argv[1]) - float(sys.argv[2]):.4f}")' "${budget}" "$(spent)")
    if python3 -I -c 'import sys; sys.exit(float(sys.argv[1]) > 0)' "${left}"; then
      echo "[bench] budget spent; stopping before ${run_id}"
      exit 3
    fi
    echo "[bench] ${run_id} with \$${left} left"
    rc=0
    # A raising reset hangs Isaac instead of exiting, so each cell gets a time limit: four hours,
    # enough for four episodes of 100 calls at a slow model's pace.
    timeout -k 120 14400 bash "${bin}/run_cell.sh" "${t}" "${c}" "${run_id}" "${left}" &
    tpid=$!
    wait "${tpid}" || rc=$?
    tpid=
    case ${rc} in
      0) ;;
      3) echo "[bench] budget spent during ${run_id}; stopping"; exit 3 ;;
      *) echo "[bench] ${run_id} exited ${rc}; going on" ;;
    esac
  done
done
echo "[bench] done, \$$(spent) of \$${budget}"
