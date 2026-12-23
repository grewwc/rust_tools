"""Persistence helpers for local charge receipts."""


class ReceiptRepository:
    def __init__(self, connection):
        self.connection = connection

    def find_by_key(self, idempotency_key):
        row = self.connection.execute(
            "SELECT idempotency_key, charge_id FROM charge_receipts "
            "WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        return row

    def insert(self, idempotency_key, charge_id):
        self.connection.execute(
            "INSERT INTO charge_receipts "
            "(idempotency_key, charge_id, created_at) "
            "VALUES (?, ?, CURRENT_TIMESTAMP)",
            (idempotency_key, charge_id),
        )
        self.connection.commit()
