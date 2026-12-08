#!/usr/bin/env bash
# Set up a checkout: the submodules, the RoboProbe patches, the AnimaSim Isaac pack and the
# dojorat:local image. RoboDojo's own setup comes first: its robodojo:cuda12.8 image, and its
# assets (init_assets.sh inside third_party/RoboDojo, or ROBODOJO_ASSETS pointing at a copy).
set -euo pipefail
. "$(dirname "$0")/env.sh"
cd "${ROOT}"
# The container has its own RoboDojo; only RoboDojo's XPolicyLab is needed here, for its client.
git submodule update --init third_party/RoboDojo third_party/RoboProbe
git -C third_party/RoboDojo submodule update --init XPolicyLab
for p in patches/roboprobe/*.patch; do
  if git -C third_party/RoboProbe apply --reverse --check "../../${p}" 2>/dev/null; then
    echo "already applied: ${p}"
  else
    git -C third_party/RoboProbe apply "../../${p}"
    echo "applied: ${p}"
  fi
done
# run_episode.sh mounts a recipe under each task module's name in RoboProbe's tree, leaving empty
# stubs there.
exclude=$(git -C third_party/RoboProbe rev-parse --git-path info/exclude)
for f in dojorat/tasks/*.py; do
  line="/policy/RoboDojo_Agent_L3_Inspect/recipes/$(basename "${f}" .py).md"
  grep -qxF "${line}" "third_party/RoboProbe/${exclude}" 2>/dev/null || echo "${line}" >> "third_party/RoboProbe/${exclude}"
done
if [[ ! -f "${ANIMASIM}/usd/animals/rat/rat.usd" ]]; then
  tmp=$(mktemp -d)
  curl -fsSL https://github.com/danwahl/animasim/releases/download/v0.4.1/animasim-isaacsim-0.4.1.tar.gz \
    | tar -xz -C "${tmp}"
  mkdir -p "$(dirname "${ANIMASIM}")"
  mv "${tmp}/AnimaSim" "${ANIMASIM}"
  rmdir "${tmp}"
fi
docker build -t dojorat:local docker
# RoboProbe's policy server runs from its own venv, built from the image's Python (docs/setup.md).
if [[ ! -x third_party/RoboProbe/.venv/bin/python ]]; then
  docker run --rm -v "${ROOT}/third_party/RoboProbe:/x" dojorat:local bash -lc \
    'cd /x && /root/miniconda3/envs/RoboDojo/bin/python -m venv .venv && .venv/bin/pip install -e . && chown -R "$1" .venv' _ "$(id -u):$(id -g)"
fi
