# Payment path notes

The queue uses at-least-once delivery. A message becomes visible again when
its visibility timeout elapses unless it has been acknowledged.

Workers also take a short-lived lease keyed by the payment idempotency key.
The lease expires by wall-clock time and is not a fencing token around the
provider call.

The legacy capture provider has no idempotency-key parameter. Every successful
`POST /v1/charges` creates a distinct provider charge. The local
`charge_receipts.idempotency_key` primary key protects receipt rows, but the
current worker checks for a receipt before capture and inserts the receipt
after capture.

Configuration is merged in this order: `default.json`, the environment named
by `PAYMENTS_ENV`, then supported process-environment overrides. The startup
record contains the effective values for this incident.
