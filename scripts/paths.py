"""What scripts/env.sh gives the shell scripts, for the Python ones: the environment, then .env, then defaults."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _dotenv():
    """KEY=VALUE lines of the repo's .env; other lines (comments, sourcing) are skipped."""
    path = ROOT / ".env"
    if not path.exists():
        return {}
    pairs = (line.split("=", 1) for line in path.read_text().splitlines() if "=" in line and not line.startswith("#"))
    return {k.strip(): v.strip().strip("'\"") for k, v in pairs}


def setting(key, default=None):
    return os.environ.get(key) or _dotenv().get(key) or default


def _path(key, default):
    return Path(setting(key, default)).resolve()


DATA = _path("DOJORAT_DATA", ROOT / "data")
