#!/usr/bin/env bash
# Run one cell: one task's benchmark layouts (bench/layouts.csv) under one condition in one sim process, each
# layout with its own walk. Each run stops if what it spends reaches the cap; a run that exits cleanly with
# layouts left (a sim that failed to start) is followed by another, up to three.
# Usage: run_cell.sh TASK CONDITION RUN_ID BUDGET_USD  (CONDITION is rat_task.PROMPTS' key, 0-5)
set -euo pipefail
bin=$(dirname "$0")
[[ "$2" =~ ^[0-5]$ ]] || { echo "CONDITION must be 0-5, got $2" >&2; exit 2; }
rows=$(python3 -I - "$1" "${bin}/../bench/layouts.csv" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[2])) if r["task"] == sys.argv[1]]
if not rows:
    sys.exit(f"no benchmark layouts for {sys.argv[1]}")
print(",".join(r["layout"] for r in rows))
print(";".join(f"{r['layout']}={r['start_x']},{r['start_y']},{r['end_x']},{r['end_y']}" for r in rows))
PY
)
layouts=$(sed -n 1p <<<"${rows}")
export RAT_WALK=$(sed -n 2p <<<"${rows}") RAT_PROMPT=$2
echo "[bench] $1 condition $2: layouts ${layouts}, walks ${RAT_WALK}"
# A sim that fails to start records the cell's remaining layouts as errors in seconds; run them again.
. "${bin}/env.sh"
for try in 1 2 3; do
  bash "${bin}/run_layouts.sh" "$1_rat" "${layouts}" "$3" "$4"
  todo=$(python3 -I "${bin}/resume_cell.py" --check "${DOJORAT_DATA}/runs/$3" "${DOJORAT_DATA}/eval_result" "$1_rat" "${layouts}")
  [[ -n "${todo}" ]] || exit 0
  echo "[bench] $3: layouts ${todo} left after run ${try}"
done
exit 1
