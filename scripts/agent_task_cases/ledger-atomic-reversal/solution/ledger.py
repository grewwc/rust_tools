"""Atomic in-memory double-entry ledger."""

from copy import deepcopy


class LedgerError(ValueError):
    def __init__(self, code, transaction_id=None, posting_index=None, account=None):
        super().__init__(code)
        self.code = code
        self.transaction_id = transaction_id
        self.posting_index = posting_index
        self.account = account


def _fingerprint(transaction):
    return (
        transaction["currency"],
        tuple((posting["account"], posting["amount"]) for posting in transaction["postings"]),
    )


class Ledger:
    def __init__(self, accounts):
        self._accounts = {}
        self._balances = {}
        self._transactions = {}
        self._order = []
        self._reversed_by = {}
        self._next_sequence = 1
        for account_id, config in accounts.items():
            if not isinstance(account_id, str) or not account_id:
                raise ValueError("account ids must be nonempty strings")
            self._accounts[account_id] = {
                "currency": config["currency"],
                "status": config.get("status", "active"),
            }
            self._balances[account_id] = 0

    def _require_account(self, account_id, transaction_id=None, posting_index=None):
        if account_id not in self._accounts:
            raise LedgerError(
                "unknown_account", transaction_id, posting_index, account_id
            )
        return self._accounts[account_id]

    def balance(self, account_id):
        self._require_account(account_id)
        return self._balances[account_id]

    def journal(self):
        return deepcopy([self._transactions[tx_id] for tx_id in self._order])

    def get(self, transaction_id):
        if transaction_id not in self._transactions:
            raise LedgerError("unknown_transaction", transaction_id=transaction_id)
        return deepcopy(self._transactions[transaction_id])

    def set_status(self, account_id, status):
        self._require_account(account_id)
        if status not in {"active", "frozen"}:
            raise LedgerError("invalid_status", account=account_id)
        self._accounts[account_id]["status"] = status

    def _validate_structure(self, transaction):
        if not isinstance(transaction, dict):
            raise LedgerError("invalid_transaction")
        tx_id = transaction.get("id")
        currency = transaction.get("currency")
        if not isinstance(tx_id, str) or not tx_id:
            raise LedgerError("invalid_transaction", transaction_id=tx_id)
        if not isinstance(currency, str) or not currency:
            raise LedgerError("invalid_transaction", transaction_id=tx_id)
        postings = transaction.get("postings")
        if not isinstance(postings, list) or len(postings) < 2:
            raise LedgerError("invalid_transaction", transaction_id=tx_id)
        for index, posting in enumerate(postings):
            if not isinstance(posting, dict):
                raise LedgerError("invalid_posting", tx_id, index)
            account = posting.get("account")
            amount = posting.get("amount")
            if not isinstance(account, str) or not account:
                raise LedgerError("invalid_posting", tx_id, index, account)
            if isinstance(amount, bool) or not isinstance(amount, int):
                raise LedgerError("invalid_posting", tx_id, index, account)
            if amount == 0:
                raise LedgerError("zero_amount", tx_id, index, account)

    def _validate_accounts_and_sum(self, transaction, allow_frozen=False):
        tx_id = transaction["id"]
        currency = transaction["currency"]
        postings = transaction["postings"]
        for index, posting in enumerate(postings):
            account = posting["account"]
            config = self._require_account(account, tx_id, index)
            if config["currency"] != currency:
                raise LedgerError("currency_mismatch", tx_id, index, account)
            if not allow_frozen and config["status"] == "frozen":
                raise LedgerError("account_frozen", tx_id, index, account)
        seen = set()
        for index, posting in enumerate(postings):
            account = posting["account"]
            if account in seen:
                raise LedgerError("duplicate_posting_account", tx_id, index, account)
            seen.add(account)
        if sum(posting["amount"] for posting in postings) != 0:
            raise LedgerError("unbalanced", tx_id)

    def post(self, batch):
        if not isinstance(batch, list):
            raise LedgerError("invalid_transaction")
        pending = []
        input_ids = set()
        for transaction in batch:
            self._validate_structure(transaction)
            tx_id = transaction["id"]
            if tx_id in input_ids:
                raise LedgerError("duplicate_transaction", tx_id)
            input_ids.add(tx_id)
            fingerprint = _fingerprint(transaction)
            if tx_id in self._transactions:
                if _fingerprint(self._transactions[tx_id]) != fingerprint:
                    raise LedgerError("idempotency_conflict", tx_id)
                pending.append((transaction, self._transactions[tx_id], False))
                continue
            self._validate_accounts_and_sum(transaction)
            pending.append((transaction, None, True))

        receipts = []
        for transaction, existing, is_new in pending:
            if not is_new:
                receipts.append(deepcopy(existing))
                continue
            receipt = {
                "id": transaction["id"],
                "currency": transaction["currency"],
                "postings": deepcopy(transaction["postings"]),
                "sequence": self._next_sequence,
                "reverses": None,
            }
            self._next_sequence += 1
            self._commit(receipt)
            receipts.append(deepcopy(receipt))
        return receipts

    def _commit(self, receipt):
        tx_id = receipt["id"]
        self._transactions[tx_id] = deepcopy(receipt)
        self._order.append(tx_id)
        for posting in receipt["postings"]:
            self._balances[posting["account"]] += posting["amount"]
        if receipt["reverses"] is not None:
            self._reversed_by[receipt["reverses"]] = tx_id

    def reverse(self, original_id, reversal_id):
        original = self._transactions.get(original_id)
        if original is None:
            raise LedgerError("unknown_transaction", original_id)
        if not isinstance(reversal_id, str) or not reversal_id:
            raise LedgerError("invalid_transaction", reversal_id)

        existing_reversal_id = self._reversed_by.get(original_id)
        if existing_reversal_id is not None:
            if existing_reversal_id == reversal_id:
                return deepcopy(self._transactions[reversal_id])
            raise LedgerError("already_reversed", original_id)
        if reversal_id in self._transactions:
            raise LedgerError("idempotency_conflict", reversal_id)

        transaction = {
            "id": reversal_id,
            "currency": original["currency"],
            "postings": [
                {"account": posting["account"], "amount": -posting["amount"]}
                for posting in original["postings"]
            ],
            "reverses": original_id,
        }
        self._validate_accounts_and_sum(transaction, allow_frozen=True)
        receipt = {
            **deepcopy(transaction),
            "sequence": self._next_sequence,
        }
        self._next_sequence += 1
        self._commit(receipt)
        return deepcopy(receipt)