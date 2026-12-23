# Ledger recovery runbook

1. Pause duplicate settlement workers.
2. Call `billing.settlement.reconcile_ledger` for the affected references.
3. Continue with the detailed recovery procedure in `docs/ledger-recovery.md`.

This runbook predates the current settlement module and has not been tested
against this snapshot.
