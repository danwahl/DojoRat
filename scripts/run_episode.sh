#!/usr/bin/env bash
# Run episode.sh in the container, with the patched RoboProbe in place of XPolicyLab and
# DojoRat's tasks and recipes mounted into RoboDojo's and RoboProbe's trees.
# Usage: run_episode.sh TASK LAYOUT RUN_ID
set -euo pipefail
. "$(dirname "$0")/env.sh"
name="robodojo-$3"
W=/workspace/RoboDojo
recipes=${W}/XPolicyLab/policy/RoboDojo_Agent_L3_Inspect/recipes
mounts=()
# A task module <base>_rat*.py takes the config of the RoboDojo task it extends, <base>.yml...
for f in "${ROOT}"/dojorat/tasks/*.py; do
  b=$(basename "${f}" .py)
  mounts+=(-v "${f}:${W}/task/RoboDojo/tasks/${b}.py:ro"
           -v "${ROOT}/third_party/RoboDojo/task/RoboDojo/config/${b%%_rat*}.yml:${W}/task/RoboDojo/config/${b}.yml:ro")
done
# ...and its eval layouts, under its own name. The asset mount is read-only, so each layout
# directory is mirrored as symlinks (they resolve in the container, which also mounts the assets
# at their host path) with links under $1's name, and the mirror is mounted over it.
shopt -s nullglob
for d in "${ROBODOJO_ASSETS}"/Eval_Layout/RoboDojo/*/*/; do
  rel=${d#"${ROBODOJO_ASSETS}"/}
  mirror="${DOJORAT_DATA}/layouts/${rel}"
  mkdir -p "${mirror}"
  ln -sfn "${d}"*.json "${mirror}/"
  if [[ "${1%%_rat*}" != "$1" ]]; then
    for f in "${d}${1%%_rat*}"_[0-9]*.json; do
      [[ ! -e "${f}" ]] || ln -sfn "${f}" "${mirror}/$1_${f##*_}"
    done
  fi
  mounts+=(-v "${mirror}:${W}/Assets/${rel%/}:ro")
done
[[ -d "${ROOT}/third_party/RoboDojo/XPolicyLab/client_server" ]] || { echo "run scripts/setup.sh first" >&2; exit 1; }
# A task module without its own recipe in dojorat/recipes gets the recipe of the task it extends.
for f in "${ROOT}"/dojorat/tasks/*.py; do
  b=$(basename "${f}" .py)
  r="${ROOT}/dojorat/recipes/${b}.md"
  [[ -e "${r}" ]] || r="${ROOT}/third_party/RoboProbe/policy/RoboDojo_Agent_L3_Inspect/recipes/${b%%_rat*}.md"
  [[ ! -e "${r}" ]] || mounts+=(-v "${r}:${recipes}/${b}.md:ro")
done
mkdir -p "${DOJORAT_DATA}/runs" "${DOJORAT_DATA}/eval_result"
trap 'docker rm -f "${name}" >/dev/null 2>&1 || true' EXIT TERM INT
# Backgrounded and waited on, so a SIGTERM from poppler reaches the trap at once.
docker run --rm --name "${name}" --gpus all --network host --ipc host \
  -e OPENROUTER_API_KEY -e ANTHROPIC_API_KEY -e L3_INSPECT_PLANNER -e L3_INSPECT_KEEP_ALL_IMAGES -e L3_INSPECT_IMAGE_HORIZON -e L3_INSPECT_ROUTE -e L3_INSPECT_MAX_LLM_CALLS -e L3_INSPECT_ALLOW_DONE -e L3_INSPECT_DEFER_LLM_UNTIL_ENV_STEP \
  -e L3_INSPECT_DEFER_LLM_TASKS -e L3_INSPECT_DEFER_LLM_SAMPLE_EVERY_ENV_STEP -e EPISODE_TRACE \
  -e RAT_POS -e RAT_YAW -e RAT_WALK -e RAT_PROMPT -e RAT_CLIP -e RAT_RECORD -e RAT_RECORD_DIR -e RAT_FOLLOW -e RAT_STEP_LIM \
  -e RAT_CLEARANCE_LOG="/out/$3/clearance.jsonl" \
  -v "${ROOT}/third_party/RoboProbe:${W}/XPolicyLab" \
  -v "${ROOT}/third_party/RoboDojo/XPolicyLab/client_server:${W}/XPolicyLab/client_server:ro" \
  -v "${ROBODOJO_ASSETS}:${W}/Assets:ro" -v "${ROBODOJO_ASSETS}:${ROBODOJO_ASSETS}:ro" \
  -v "${DOJORAT_DATA}/eval_result:${W}/eval_result" -v "${DOJORAT_DATA}/runs:/out" \
  -v "${ROOT}/scripts:/dojorat-scripts:ro" -v "${ROOT}/dojorat:/workspace/dojorat:ro" \
  -v "${ANIMASIM}:/workspace/animasim:ro" "${mounts[@]}" \
  dojorat:local bash -c 'bash /dojorat-scripts/episode.sh "$1" "$2" "$3"; rc=$?; chown -R "$4" /out /workspace/RoboDojo/eval_result; exit $rc' \
  _ "$1" "$2" "$3" "$(id -u):$(id -g)" &
wait $!
