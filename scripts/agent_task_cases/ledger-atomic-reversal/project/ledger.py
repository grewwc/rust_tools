"""Public API for the ledger task. Implement the contract in task.md."""


class LedgerError(ValueError):
    def __init__(self, code, transaction_id=None, posting_index=None, account=None):
        super().__init__(code)
        self.code = code
        self.transaction_id = transaction_id
        self.posting_index = posting_index
        self.account = account


class Ledger:
    def __init__(self, accounts):
        raise NotImplementedError("implement Ledger")

    def balance(self, account_id):
        raise NotImplementedError

    def journal(self):
        raise NotImplementedError

    def get(self, transaction_id):
        raise NotImplementedError

    def set_status(self, account_id, status):
        raise NotImplementedError

    def post(self, batch):
        raise NotImplementedError

    def reverse(self, original_id, reversal_id):
        raise NotImplementedError