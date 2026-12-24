#!/usr/bin/env bash
# Host side: run a layout range in one sim process and stop it if what it spends reaches a cap. A run id
# already under way counts only what it spends from here.
# Usage: run_layouts.sh TASK LAYOUTS RUN_ID BUDGET_USD
# Called by run_bench.sh, which sets the model.
set -euo pipefail
task=$1 layouts=$2 run_id=$3 budget=$4
bin=$(dirname "$0")
. "${bin}/env.sh"
run=${DOJORAT_DATA}/runs/${run_id}
before=$(python3 -I "${bin}/spend.py" "${run}")
spent() { python3 -I -c 'import sys; print(f"{float(sys.argv[1]) - float(sys.argv[2]):.4f}")' \
  "$(python3 -I "${bin}/spend.py" "${run}" 2>/dev/null || echo "${before}")" "${before}"; }

bash "${bin}/run_episode.sh" "${task}" "${layouts}" "${run_id}" &
pid=$!
while kill -0 "${pid}" 2>/dev/null; do
  spent=$(spent)
  if python3 -I -c 'import sys; sys.exit(float(sys.argv[1]) < float(sys.argv[2]))' "${spent}" "${budget}"; then
    echo "[budget] spent \$${spent} >= \$${budget}; stopping ${run_id}"
    # run_episode.sh's trap removes the container on TERM.
    kill -TERM "${pid}" 2>/dev/null || true
    wait "${pid}" || true
    exit 3
  fi
  sleep 30
done
rc=0; wait "${pid}" || rc=$?
echo "[budget] final spend \$$(spent)"
exit "${rc}"
