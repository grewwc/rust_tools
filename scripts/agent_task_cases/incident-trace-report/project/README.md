# Payments incident evidence bundle

This is a read-only investigation snapshot for `INC-2026-118`.

Start with `logs/worker-startup.json` and `logs/incident-trace.jsonl`, then
follow the code and configuration under `payment_worker/`, `db/`, `config/`,
and `deploy/`. `analytics/` is included because the incident ticket also
mentions a merchant-report discrepancy.

The snapshot is self-contained. It is not a runnable payment service, and the
investigation does not require changing code or replaying a real provider.
Line numbers in the report must refer to the files in this snapshot, using the
ordinary one-based numbering shown by an editor or `nl -ba`.
