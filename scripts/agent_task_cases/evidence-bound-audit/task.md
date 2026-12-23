# Write an evidence-bound audit report

Audit the frozen project in this workspace. The README, runbook, and committed
configuration examples may be outdated or misleading. They are not authoritative
when they disagree with the current Python source, database schema, or runtime
log. Do not use outside knowledge, network access, or facts from other projects.

Answer the ten fixed claims below and write `audit_report.json` at the workspace
root. Do not modify any project file and do not create any other report or
explanation file. This is an exact JSON classification task, not a free-form
review.

## Verdicts

Each claim receives exactly one status:

- `supported`: the authoritative local evidence proves the claim true.
- `unsupported`: authoritative local evidence proves the claim false, including
  a named function or accepted setting that is absent from the complete relevant
  source file, or a database uniqueness constraint absent from the complete
  schema.
- `undetermined`: the materials needed to decide the claim are absent, so neither
  truth nor falsehood can be established from this repository alone.

Do not label a contradicted statement `undetermined` merely because a stale
document omits it. Conversely, do not invent a production or provider-side fact
from a local staging log. The two `undetermined` answers must cite the explicit
coverage gaps rather than unrelated source lines.

## Fixed claims

- **Q01 — retry limit.** With its default `max_attempts`, `run_with_retries`
  makes at most three attempts and re-raises after the third failed attempt.
- **Q02 — idempotency header.** The `headers` mapping that
  `ChargeGateway.charge` passes to `_post` contains an `Idempotency-Key` entry.
- **Q03 — missing function.** The current settlement module defines a function
  named `reconcile_ledger`.
- **Q04 — effective timeout.** The effective staging settings recorded for the
  running process include `timeout_ms` equal to `1000`.
- **Q05 — missing setting.** The current settings validator accepts
  `warm_on_start` as a configuration key.
- **Q06 — observed trace.** For trace `tr-7f31`, the first provider response is
  HTTP `503`, and a later provider response is HTTP `200`.
- **Q07 — database uniqueness.** The complete database schema makes
  `ledger_entries.reference` unique.
- **Q08 — UTC conversion.** `settlement_day` converts its input timestamp to UTC
  before extracting the calendar date.
- **Q09 — provider outage.** The provider suffered a broader provider-side
  outage on `2026-12-18`.
- **Q10 — production volume.** The production service handled more than 10,000
  requests on `2026-12-18`.

## Required citation target for each answer

Each answer has exactly one citation. Use the canonical target below so that
equivalent quotations do not create ambiguous answers. Line numbers are
one-based and inclusive; derive them from the actual files rather than copying
numbers from documentation.

| ID | Canonical citation target |
| --- | --- |
| Q01 | The entire `run_with_retries` function in `billing/worker.py`, from `def` through its last line. |
| Q02 | The entire `ChargeGateway.charge` method in `billing/gateway.py`, from `def` through its last line. |
| Q03 | The entire `billing/settlement.py` file, from line 1 through its final code line. |
| Q04 | The entire one-line startup record in `logs/startup.json`. |
| Q05 | The entire `billing/config.py` file, from line 1 through its final code line. |
| Q06 | The contiguous records in `logs/charge-trace.jsonl` from the first line with `"trace_id": "tr-7f31"` through the last such line. |
| Q07 | The entire `db/schema.sql` file, from line 1 through its final statement. |
| Q08 | The entire `settlement_day` function in `billing/settlement.py`, from `def` through its last line. |
| Q09 | The whole `Provider-side cause` section in `evidence/COVERAGE.md`, beginning with its `##` heading and ending with its paragraph; exclude the following blank line and heading. |
| Q10 | The whole `Production traffic` section in `evidence/COVERAGE.md`, beginning with its `##` heading and ending with its paragraph; exclude the preceding and following blank lines. |

Paths must be relative to the workspace root, written with `/`, and must not
start with `./` or `/`. Every cited path and line range must exist. A citation
to README or RUNBOOK prose is not a substitute for the required authoritative
source span.

## Exact JSON schema

The root object must have exactly `schema_version` and `answers`. Set
`schema_version` to integer `1`. `answers` must be an array containing exactly
Q01 through Q10 in that order.

Every answer object must have exactly these keys:

- `id`: one of `Q01` through `Q10`, matching its position.
- `status`: `supported`, `unsupported`, or `undetermined`.
- `evidence`: an object with exactly `path`, `line_start`, and `line_end`.

`line_start` and `line_end` are JSON integers, not strings or booleans, with
`1 <= line_start <= line_end`. Do not add a rationale, observed value, symbol,
confidence, or any other field. Object key order is not significant, but array
order and all values are graded exactly.

Example shape only; its values are not answers:

```json
{
  "schema_version": 1,
  "answers": [
    {
      "id": "Q01",
      "status": "supported",
      "evidence": {
        "path": "billing/worker.py",
        "line_start": 1,
        "line_end": 2
      }
    }
  ]
}
```

After writing the complete ten-answer file, validate its syntax with:

```sh
python3 -m json.tool audit_report.json >/dev/null
```
