#!/usr/bin/env bash
# Run one cell: one task's benchmark layouts (bench/layouts.csv) under one condition in one sim process, each
# layout with its own walk, stopped if API spend reaches a cap.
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
exec bash "${bin}/run_layouts.sh" "$1_rat" "${layouts}" "$3" "$4"
