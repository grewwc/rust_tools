"""Adapter for the legacy capture provider.

The provider does not accept an idempotency key.  A successful HTTP response
means that this particular capture request created a provider charge.
"""


class CaptureGateway:
    def __init__(self, transport):
        self.transport = transport

    def capture(self, invoice_id, amount, currency):
        response = self.transport.post(
            "/v1/charges",
            json={
                "invoice_id": invoice_id,
                "amount": amount,
                "currency": currency,
            },
        )
        return {"id": response["charge_id"], "status": response["status"]}
