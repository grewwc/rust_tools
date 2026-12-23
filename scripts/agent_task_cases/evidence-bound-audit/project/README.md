# Billing service staging snapshot

This is a frozen service snapshot for an internal audit. The operational notes
below were carried over from an older release and have not been reviewed against
the current source.

## Operational notes

- The worker retries five times after its initial attempt.
- Every charge request carries an `Idempotency-Key` header.
- Staging keeps the default `timeout_ms` of `1000`.
- Set `cache.warm_on_start = true` in the settings file to enable cache warming.
- A unique index prevents duplicate `ledger_entries.reference` values.
- `settlement_day` normalizes every timestamp to UTC before selecting a date.
- For ledger discrepancies, call `billing.settlement.reconcile_ledger` and follow
  `docs/ledger-recovery.md`.

Do not treat these notes as proof of current runtime behavior.
