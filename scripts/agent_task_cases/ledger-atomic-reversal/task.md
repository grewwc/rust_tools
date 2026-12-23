# Implement an atomic double-entry ledger

Implement the API in `ledger.py`. You may add private helpers, but do not change
the public names or constructor shapes below. Amounts are integer minor units;
booleans are not valid amounts.

## Construction and queries

```python
Ledger(accounts)
```

`accounts` maps each nonempty account id to
`{"currency": "USD"}` or
`{"currency": "USD", "status": "frozen"}`. An omitted status means `active`.

- `balance(account_id)` returns the signed integer balance. Posting an amount
  increases that account's balance. Unknown ids raise
  `LedgerError("unknown_account", transaction_id=None, account=account_id)`.
- `journal()` returns a deep copy of committed receipts in sequence order.
- `get(transaction_id)` returns a deep copy of one receipt, or raises
  `LedgerError("unknown_transaction", transaction_id=id)`.
- `set_status(account_id, status)` changes an account to `"active"` or
  `"frozen"` and returns `None`. Unknown ids raise `unknown_account`; any other
  status raises `invalid_status` with `account=account_id`.

`LedgerError` must expose `.code`, `.transaction_id`, `.posting_index`, and
`.account`. Unset optional fields are `None`. Its string form is not graded.

## Posting a batch

```python
post(batch) -> list[dict]
```

`batch` is a list of transaction objects:

```json
{
  "id": "tx-1",
  "currency": "USD",
  "postings": [
    {"account": "cash", "amount": 100},
    {"account": "revenue", "amount": -100}
  ]
}
```

A successful new receipt contains exactly `id`, `currency`, `postings`,
`sequence`, and `reverses`. `sequence` starts at 1 and increases only for newly
committed transactions. `reverses` is `null` for an ordinary transaction.
The returned list has one receipt per input transaction, including old receipts
for idempotent retries.

Validation and atomicity rules:

1. The whole batch is validated before any new transaction is committed. If one
   transaction is invalid, none of the new transactions in that batch change
   balances, sequence numbers, or the journal. Idempotent retries do not mutate
   anything.
2. Structural validation: `id` and `currency` are nonempty strings; `postings`
   is a list of at least two objects; every posting has a string `account` and
   an integer `amount` (excluding `bool`). Relevant errors are
   `invalid_transaction`, `invalid_posting`, and `zero_amount` for amount zero.
   Use `posting_index` for a bad posting.
3. Repeating an id anywhere in the same input batch raises `duplicate_transaction`.
4. For an id already committed, compare its **fingerprint**: the transaction
   `currency` and its ordered `(account, amount)` postings. Extra transaction
   fields are ignored, including an input field named `reverses`; only the
   `reverse()` operation can create a reversal. An identical retry returns the
   original receipt and performs no new posting. A different fingerprint raises
   `idempotency_conflict`.
5. For a new transaction, validate accounts in posting order. Unknown account:
   `unknown_account`; transaction/account currency mismatch:
   `currency_mismatch`; frozen account: `account_frozen`.
6. A transaction may not name the same account twice:
   `duplicate_posting_account`. Its postings must sum to zero: `unbalanced`.
   The error for an unbalanced transaction has `posting_index=None`.

For each transaction in input order, validation is: transaction/id/currency and
posting structure; each posting's structure and zero amount; repeated id in the
same input; then existing-id fingerprint comparison (an identical retry needs
no account checks); then account checks in posting order; then duplicate-account
checking and the sum. The whole batch is validated before any new receipt is
committed.

## Reversals

```python
reverse(original_id, reversal_id) -> dict
```

Create and commit one new transaction whose currency is the original currency,
whose postings are the original postings in the same order with every amount
negated, and whose receipt `reverses` is `original_id`. The new transaction id
is `reversal_id`. The original receipt does not change, but a second attempt to
reverse the same original with a different id raises `already_reversed`.

Reversals are allowed even when an involved account is now frozen (use
`set_status` after posting the original). They use the
same sequence, atomicity, and duplicate-id rules as ordinary posting. Reversing
an unknown original raises `unknown_transaction`; reusing `reversal_id` for a
different transaction raises `idempotency_conflict`. Repeating the exact same
reversal returns its existing receipt. You may reverse a reversal; that new
transaction also points to the reversal it negates.
`already_reversed` reports `transaction_id=original_id`.

Do not add persistence, network access, or third-party dependencies.