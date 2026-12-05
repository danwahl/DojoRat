# Sourced by the other scripts: repo paths, with .env (gitignored) for this machine's settings.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -f "${ROOT}/.env" ]]; then set -a; . "${ROOT}/.env"; set +a; fi
# Absolute, since docker reads a relative -v source as a volume name.
DOJORAT_DATA=$(realpath -m "${DOJORAT_DATA:-${ROOT}/data}")  # runs/ and eval_result/
ROBODOJO_ASSETS=$(realpath -m "${ROBODOJO_ASSETS:-${ROOT}/third_party/RoboDojo/.cache/robodojo_assets_repo/Assets}")
ANIMASIM=$(realpath -m "${ANIMASIM:-${ROOT}/assets/animasim-isaacsim-0.4.1}")
