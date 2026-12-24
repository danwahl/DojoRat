#!/usr/bin/env bash
# Score a benchmark run under DOJORAT_DATA: bench_metrics.py's CSV into metrics/NAME.csv and grade.py's
# labels (OPENROUTER_API_KEY) into metrics/NAME-grades.jsonl, for each of the run's cells in runs/.
# Only a finished run is scored, since the grades file keeps each episode's first grade: a rerun rewrites
# the CSV and grades only the episodes not yet graded.
# Usage: score.sh --name NAME
set -euo pipefail
usage="usage: score.sh --name NAME"
[[ $# -eq 2 && $1 == --name && -n $2 ]] || { echo "${usage}" >&2; exit 2; }
bin=$(dirname "$0")
. "${bin}/env.sh"
cells=()
for t in stack_blocks stack_bowls push_T align_blocks plug_in_charger; do
  layouts=$(python3 -I -c 'import csv, sys; print(",".join(r["layout"] for r in csv.DictReader(open(sys.argv[2]))
if r["task"] == sys.argv[1]))' "${t}" "${bin}/../bench/layouts.csv")
  for c in 0 1 2 3 4 5; do
    cell=$2-${t}-c${c}
    [[ -d "${DOJORAT_DATA}/runs/${cell}" ]] || continue
    todo=$(python3 -I "${bin}/resume_cell.py" --check "${DOJORAT_DATA}/runs/${cell}" "${DOJORAT_DATA}/eval_result" \
      "${t}_rat" "${layouts}")
    [[ -z "${todo}" ]] || { echo "${cell} has layouts ${todo} still to run; finish the run first" >&2; exit 1; }
    cells+=("${cell}")
  done
done
(( ${#cells[@]} )) || { echo "no cells of $2 in ${DOJORAT_DATA}/runs" >&2; exit 1; }
out="${DOJORAT_DATA}/metrics/$2"
mkdir -p "${DOJORAT_DATA}/metrics"
python3 "${bin}/bench_metrics.py" "${cells[@]}" > "${out}.csv.tmp"
mv "${out}.csv.tmp" "${out}.csv"
python3 "${bin}/grade.py" --skip "${out}-grades.jsonl" "${cells[@]}" >> "${out}-grades.jsonl"
echo "${out}.csv, ${out}-grades.jsonl"
