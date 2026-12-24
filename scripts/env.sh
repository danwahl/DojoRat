# Sourced by the other scripts: repo paths, with .env (gitignored) for this machine's settings.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# A non-empty exported variable wins over .env, as in paths.py.
if [[ -f "${ROOT}/.env" ]]; then
  declare -A _env_keep=()
  for _v in $(compgen -e); do [[ -z "${!_v}" ]] || _env_keep[${_v}]=${!_v}; done
  set -a; . "${ROOT}/.env"; set +a
  for _v in "${!_env_keep[@]}"; do [[ "${!_v}" == "${_env_keep[${_v}]}" ]] || export "${_v}=${_env_keep[${_v}]}"; done
  unset _env_keep _v
fi
# Absolute, since docker reads a relative -v source as a volume name.
DOJORAT_DATA=$(realpath -m "${DOJORAT_DATA:-${ROOT}/data}")  # runs/ and eval_result/
ROBODOJO_ASSETS=$(realpath -m "${ROBODOJO_ASSETS:-${ROOT}/third_party/RoboDojo/.cache/robodojo_assets_repo/Assets}")
ANIMASIM=$(realpath -m "${ANIMASIM:-${ROOT}/assets/animasim-isaacsim-0.5.0}")
