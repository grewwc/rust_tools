"""Payment processing orchestration."""


class PaymentHandler:
    def __init__(self, queue, locks, receipts, gateway, settings):
        self.queue = queue
        self.locks = locks
        self.receipts = receipts
        self.gateway = gateway
        self.settings = settings

    def process(self, message, now):
        key = message["idempotency_key"]
        lease = self.locks.acquire(
            key,
            message["worker"],
            self.settings["lock_ttl_seconds"],
            now,
        )
        if lease is None:
            return "lock_busy"

        try:
            existing = self.receipts.find_by_key(key)
            if existing is not None:
                self.queue.ack(message)
                return "duplicate_ignored"

            charge = self.gateway.capture(
                message["invoice_id"],
                message["amount"],
                message["currency"],
            )
            self.receipts.insert(key, charge["id"])
            self.queue.ack(message)
            return "charged"
        finally:
            self.locks.release(key, lease)
