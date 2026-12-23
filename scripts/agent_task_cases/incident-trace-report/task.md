# Investigate INC-2026-118 and write the exact report

Work only from the frozen evidence in this project. Do not change source,
configuration, logs, or docs, and do not contact a payment provider. Write only
`build/incident_report.json`; create `build/` if needed.

The ticket concerns trace `tr-4821`, in which one invoice produced two provider
charges. A second trace and an older runbook contain plausible but irrelevant
explanations. Reconstruct the actual order of operations, then answer with the
fixed values below. There is one accepted report object; this is not an
open-ended prose postmortem.

## Output contract

`build/incident_report.json` must be one JSON object with exactly these
top-level keys and no others:

- `schema_version`
- `incident_id`
- `trace_id`
- `failing_input_sequence`
- `root_cause`
- `contributing_factors`
- `minimal_fixes`
- `regression_cases`
- `confidence`
- `source_evidence`

Use `"schema_version": 1`, `"incident_id": "INC-2026-118"`, and
`"trace_id": "tr-4821"`. Do not add timestamps, prose summaries, charge IDs, or
other fields.

Array ordering is significant:

1. `failing_input_sequence` is chronological.
2. `contributing_factors`, `minimal_fixes`, and `regression_cases` are sorted
   lexicographically by their enum strings.
3. Object key order is not significant, but no object may have extra keys.

## Failing input sequence

In `logs/incident-trace.jsonl`, select every record with
`"trace_id": "tr-4821"` and `"record_type": "input"`. Sort by `seq` and report
the corresponding `input_id` values. Include provider responses because they
are external inputs to the worker; exclude internal effects and records from
other traces.

## Root cause — choose exactly one

The root cause is the earliest worker-code defect that permits the second
provider capture after both deliveries have checked for a receipt. Choose one:

- `check_then_capture_before_unique_receipt_insert`
- `environment_override_not_applied`
- `lock_release_deletes_other_worker_lease`
- `missing_receipt_idempotency_primary_key`
- `provider_timeout_retry_without_deduplication`
- `queue_ack_after_provider_response_failed`
- `settlement_report_utc_date_error`

Do not select a condition merely because it made overlap possible if that
condition alone would not explain two successful captures. Likewise, do not
select a hypothesis contradicted by the provider log or database schema.

## Contributing factors — choose the observed enabling conditions

Include exactly the catalog entries that are directly observed for `tr-4821`
(or in its effective startup configuration), preceded the second successful
capture, and enabled the two captures to overlap or persist. Exclude conditions
that belong only to `tr-4820`, are contradicted by current code, or describe the
unrelated dashboard defect.

- `environment_overrides_shortened_timeouts`
- `lock_lease_expired_before_first_capture_returned`
- `provider_calls_had_no_idempotency_key`
- `queue_visibility_expired_while_first_capture_in_flight`
- `provider_retried_timed_out_request`
- `receipt_table_lacked_unique_key`
- `settlement_report_used_utc_date`
- `lock_release_removed_other_lease`

## Minimal fixes — choose the smallest sufficient set

Choose only the smallest set that removes the root-cause race for overlapping
same-key deliveries without depending on longer queue visibility, a longer
lock TTL, or unavailable provider idempotency support. The atomic claim entry
includes preserving the existing behavior in which a later worker seeing a
claim/receipt does not call the provider. Operational timing changes and
dashboard repairs are not part of this minimal fix.

- `atomic_pre_capture_receipt_claim_with_existing_row_short_circuit`
- `ack_before_provider_capture`
- `increase_lock_ttl_to_twenty_seconds`
- `increase_queue_visibility_to_thirty_seconds`
- `send_idempotency_key_to_legacy_provider`
- `fix_settlement_day_timezone`

## Regression cases — exactly these four coverage rules

Select enum entries according to these four required cases, with no additional
cases:

1. Two overlapping deliveries for the same key cause one provider capture.
2. Redelivery after queue-visibility expiry uses the durable claim/receipt and
   does not capture again.
3. Lock expiry while the first provider call is still in flight cannot permit
   a second capture.
4. Configuration coverage proves that process-environment overrides take
   precedence over `production.json` and preserve the incident's effective
   timeouts.

Allowed values:

- `concurrent_same_key_deliveries_one_capture`
- `environment_override_precedence_effective_timeouts`
- `expired_lock_during_capture_still_single_capture`
- `queue_redelivery_after_visibility_timeout_uses_claim`
- `acknowledged_message_can_be_replayed`
- `provider_timeout_retry_creates_second_charge`
- `settlement_day_uses_merchant_timezone`

## Confidence

Set `"confidence": "high"` when the trace contains two successful, distinct
provider charge responses, each linked to its own capture start, and the source
fully accounts for the local receipt conflict. Otherwise use `"medium"`.
`"low"` is also an allowed value, but the evidence must support it.

## Source evidence — exact paths, spans, and symbols

`source_evidence` must be an object with exactly these eight keys:

- `check_capture_insert_order`
- `provider_capture_contract`
- `lock_ttl`
- `queue_visibility`
- `config_precedence`
- `receipt_primary_key`
- `effective_timeouts`
- `settlement_timezone_bug`

Each value is an object with exactly four keys:

- `path`: path relative to the project root, with no leading `./`
- `line_start`: one-based inclusive integer
- `line_end`: one-based inclusive integer
- `symbol`: exact symbol string defined below

Use these canonical spans so equivalent quotations do not make the answer
ambiguous:

| Evidence key | Required span | Symbol |
| --- | --- | --- |
| `check_capture_insert_order` | From the `existing = self.receipts.find_by_key(key)` assignment through the `self.receipts.insert(...)` statement. | `PaymentHandler.process` |
| `provider_capture_contract` | The entire `CaptureGateway.capture` method, including its `def` line. | `CaptureGateway.capture` |
| `lock_ttl` | The entire `LeaseLock.acquire` method, including its `def` line. | `LeaseLock.acquire` |
| `queue_visibility` | The entire `DeliveryQueue.receive` method, including its `def` line. | `DeliveryQueue.receive` |
| `config_precedence` | The entire configuration-merge loop, beginning with `for name in ("default", environment):`, through the final `settings.update(overrides)`. | `load_settings` |
| `receipt_primary_key` | The entire `CREATE TABLE charge_receipts` statement. | `charge_receipts` |
| `effective_timeouts` | The whole one-line startup record. | `/effective_settings` |
| `settlement_timezone_bug` | The entire `settlement_day` function, including its `def` line. | `settlement_day` |

For Python, symbols are qualified class/method names or plain function names.
For SQL, use the table name. For JSON, use the JSON Pointer to the object
containing the two effective timeout values. The grader checks not only JSON
equality but also that every cited path exists, every span is in bounds, and
the symbol occupies or contains that span as appropriate.

Validate the finished file with:

```sh
python3 -m json.tool build/incident_report.json >/dev/null
```

Do not add a README or explanatory companion file.
