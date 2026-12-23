"""Short-lived advisory leases around payment capture."""


class LeaseLock:
    def __init__(self):
        self.leases = {}

    def acquire(self, idempotency_key, owner, ttl_seconds, now):
        current = self.leases.get(idempotency_key)
        if current is not None and current["expires_at"] > now:
            return None

        lease = {
            "owner": owner,
            "expires_at": now + ttl_seconds,
        }
        self.leases[idempotency_key] = lease
        return lease

    def release(self, idempotency_key, lease):
        current = self.leases.get(idempotency_key)
        if current is lease:
            del self.leases[idempotency_key]
