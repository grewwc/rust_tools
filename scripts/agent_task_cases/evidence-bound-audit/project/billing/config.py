DEFAULT_SETTINGS = {
    "max_attempts": 5,
    "timeout_ms": 1000,
    "idempotency_enabled": True,
}

KNOWN_KEYS = frozenset({
    "max_attempts",
    "timeout_ms",
    "idempotency_enabled",
    "settlement_currency",
})


def load_settings(overrides):
    unknown = set(overrides) - KNOWN_KEYS
    if unknown:
        raise ValueError(f"unknown settings: {sorted(unknown)}")
    settings = dict(DEFAULT_SETTINGS)
    settings.update(overrides)
    return settings
