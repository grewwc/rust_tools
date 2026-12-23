"""Configuration loading with documented deployment overrides."""

import json
import os
from pathlib import Path


ENVIRONMENT_KEYS = {
    "PAYMENTS_QUEUE_VISIBILITY_SECONDS": "queue_visibility_seconds",
    "PAYMENTS_LOCK_TTL_SECONDS": "lock_ttl_seconds",
}


def load_settings(config_dir, environment, environ=None):
    environ = os.environ if environ is None else environ
    config_dir = Path(config_dir)
    settings = {}

    for name in ("default", environment):
        path = config_dir / f"{name}.json"
        with path.open(encoding="utf-8") as handle:
            settings.update(json.load(handle))

    overrides = {}
    for variable, setting_name in ENVIRONMENT_KEYS.items():
        if variable in environ:
            overrides[setting_name] = int(environ[variable])
    settings.update(overrides)
    return settings
