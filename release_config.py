"""Read user-supplied settings without discovering local study materials."""
import json
import math
import os
from functools import lru_cache
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent


@lru_cache
def _settings():
    raw = Path(os.environ.get("FD_THERMAL_CONFIG", "config.local.json"))
    path = raw if raw.is_absolute() else REPOSITORY / raw
    if not path.is_file():
        raise FileNotFoundError(
            "Create config.local.json from config.example.json, or set FD_THERMAL_CONFIG. "
            "See docs/inputs.md."
        )
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def value(name):
    """Get a required string setting, reporting its key if omitted."""
    result = _settings().get("inputs", {}).get(name)
    if not isinstance(result, str) or not result.strip():
        raise ValueError(f"Supply inputs.{name} in the local configuration.")
    return result


def has_value(name):
    """Check whether the caller supplied an optional input setting."""
    configured = Path(os.environ.get("FD_THERMAL_CONFIG", "config.local.json"))
    if not (REPOSITORY / configured).is_file():
        return False
    return _settings().get("inputs", {}).get(name) is not None


def local_path(name):
    """Resolve a user-supplied path relative to this repository when appropriate."""
    path = Path(value(name))
    return path if path.is_absolute() else REPOSITORY / path


def expected(name):
    """Return an external reference value for an original frozen-result check."""
    result = _settings().get("acceptance_reference", {}).get(name)
    if type(result) not in (int, float) or not math.isfinite(result):
        raise ValueError(f"Supply a finite acceptance_reference.{name} from your authorized inputs.")
    return result

