class ChargeGateway:
    def __init__(self, base_url):
        self.base_url = base_url

    def charge(self, amount_cents, reference):
        headers = {"Content-Type": "application/json"}
        payload = {
            "amount_cents": amount_cents,
            "reference": reference,
        }
        return self._post("/v1/charges", payload, headers)

    def _post(self, path, payload, headers):
        raise NotImplementedError("transport is omitted from the frozen snapshot")
