# INC-2026-118 postmortem draft (unverified)

One hypothesis is that the gateway automatically retried a timed-out POST.
That would explain two provider charge IDs without two queue deliveries.

The draft also proposes fixing the merchant dashboard timezone because the
ticket includes a payment whose settlement date moved from November 17 to
November 18. No dashboard function participates in capture, receipt insertion,
locking, or acknowledgement.

These are hypotheses. Use the ordered events and current source to decide what
actually happened in trace `tr-4821`.
