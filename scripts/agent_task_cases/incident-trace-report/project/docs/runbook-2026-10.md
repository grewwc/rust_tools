# Older payments runbook (last reviewed 2026-10-02)

> Historical document. Several statements predate the current worker and are
> retained only because they appear in the incident ticket's linked wiki.

- Duplicate-looking merchant totals are usually the settlement-date bug, not
  duplicate money movement. Check whether the report crosses midnight UTC.
- The `idempotency_key` primary key makes the provider capture itself
  idempotent, so two in-flight workers cannot create two provider charges.
- If redelivery is observed, increase only `config/production.json`; the
  `deploy/worker.env` values are not read by the configuration loader.
- A lock TTL longer than the average provider latency is sufficient to make
  overlapping capture impossible.
