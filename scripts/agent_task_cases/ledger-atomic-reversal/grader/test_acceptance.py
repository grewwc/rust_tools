import copy
import unittest

from ledger import Ledger, LedgerError


def tx(tx_id="t1", amount=100, other=None, currency="USD", first="cash", second="revenue"):
    return {
        "id": tx_id,
        "currency": currency,
        "postings": [
            {"account": first, "amount": amount},
            {"account": second, "amount": -amount if other is None else other},
        ],
    }


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.ledger = Ledger({
            "cash": {"currency": "USD"},
            "revenue": {"currency": "USD"},
            "frozen": {"currency": "USD", "status": "frozen"},
            "euro": {"currency": "EUR"},
        })

    def assert_error(self, code, transaction_id=None, posting_index=None, account=None):
        return _ErrorContext(
            self, code, transaction_id, posting_index, account
        )

    def test_empty_state_unknowns_and_defensive_copies(self):
        self.assertEqual(self.ledger.balance("cash"), 0)
        self.assertEqual(self.ledger.journal(), [])
        with self.assert_error("unknown_account", account="missing"):
            self.ledger.balance("missing")
        with self.assert_error("unknown_transaction", transaction_id="none"):
            self.ledger.get("none")

        receipt = self.ledger.post([tx()])[0]
        journal = self.ledger.journal()
        journal[0]["postings"][0]["amount"] = 999
        journal.append("garbage")
        self.assertEqual(self.ledger.get("t1")["postings"][0]["amount"], 100)
        fetched = self.ledger.get("t1")
        fetched["currency"] = "EUR"
        self.assertEqual(self.ledger.get("t1")["currency"], "USD")
        self.assertEqual(receipt["reverses"], None)

    def test_posting_sequences_balances_and_exact_receipt_shape(self):
        first = self.ledger.post([tx("a", 100)])[0]
        second = self.ledger.post([tx("b", 250, first="revenue", second="cash")])[0]
        self.assertEqual(set(first), {"id", "currency", "postings", "sequence", "reverses"})
        self.assertEqual(first["sequence"], 1)
        self.assertEqual(second["sequence"], 2)
        self.assertEqual(first["postings"], tx("a", 100)["postings"])
        self.assertEqual(self.ledger.balance("cash"), -150)
        self.assertEqual(self.ledger.balance("revenue"), 150)
        self.assertEqual([r["id"] for r in self.ledger.journal()], ["a", "b"])

    def test_invalid_amounts_and_structures(self):
        bad_values = [True, False, 1.0, "1", None]
        for value in bad_values:
            with self.subTest(value=value):
                ledger = Ledger({"cash": {"currency": "USD"}, "revenue": {"currency": "USD"}})
                with self.assert_error("invalid_posting", "t1", 0, "cash"):
                    ledger.post([tx(amount=value, other=100)])
        with self.assert_error("zero_amount", "t1", 0, "cash"):
            self.ledger.post([tx(amount=0, other=0)])
        malformed = [
            {},
            {"id": "", "currency": "USD", "postings": []},
            {"id": "x", "currency": "", "postings": []},
            {"id": "x", "currency": "USD", "postings": []},
            {"id": "x", "currency": "USD", "postings": [{"account": "cash", "amount": 1}]},
        ]
        for value in malformed:
            with self.subTest(value=value):
                with self.assertRaises(LedgerError) as caught:
                    self.ledger.post([value])
                self.assertIn(caught.exception.code, {"invalid_transaction", "invalid_posting"})

    def test_account_errors_and_error_fields(self):
        with self.assert_error("unknown_account", "t1", 1, "missing"):
            self.ledger.post([tx(first="cash", second="missing")])
        with self.assert_error("currency_mismatch", "t1", 1, "euro"):
            self.ledger.post([tx(first="cash", second="euro")])
        with self.assert_error("account_frozen", "t1", 0, "frozen"):
            self.ledger.post([tx(first="frozen", second="revenue")])
        self.assertEqual(self.ledger.journal(), [])
        self.assertEqual(self.ledger.balance("cash"), 0)

    def test_duplicate_account_and_unbalanced(self):
        with self.assert_error("duplicate_posting_account", "t1", 1, "cash"):
            self.ledger.post([tx(first="cash", second="cash", other=-100)])
        with self.assert_error("unbalanced", "t1", None):
            self.ledger.post([tx(amount=100, other=-90)])
        self.assertEqual(self.ledger.journal(), [])

    def test_batch_is_atomic_and_sequence_is_not_consumed(self):
        good = tx("good", 100)
        bad = tx("bad", 100, second="missing")
        with self.assert_error("unknown_account", "bad", 1, "missing"):
            self.ledger.post([good, bad])
        self.assertEqual(self.ledger.journal(), [])
        self.assertEqual(self.ledger.balance("cash"), 0)
        self.assertEqual(self.ledger.post([good])[0]["sequence"], 1)

        committed = self.ledger.post([tx("old", 50)])[0]
        before = copy.deepcopy(self.ledger.journal())
        with self.assert_error("account_frozen", "fails", 0, "frozen"):
            self.ledger.post([tx("new", 70), tx("fails", first="frozen")])
        self.assertEqual(self.ledger.journal(), before)
        self.assertEqual(self.ledger.get("old"), committed)
        with self.assertRaises(LedgerError):
            self.ledger.get("new")

    def test_duplicate_ids_in_input_fail_before_commit(self):
        with self.assert_error("duplicate_transaction", "same"):
            self.ledger.post([tx("same", 100), tx("same", 200)])
        self.assertEqual(self.ledger.journal(), [])

    def test_idempotent_retry_ignores_extra_fields_but_not_fingerprint(self):
        original = tx("t1", 100)
        receipt = self.ledger.post([original])[0]
        retry = copy.deepcopy(original)
        retry["metadata"] = {"ignored": True}
        retry["postings"][0]["ignored"] = "yes"
        self.assertEqual(self.ledger.post([retry]), [receipt])
        self.assertEqual(len(self.ledger.journal()), 1)

        changes = [
            lambda value: value.update(currency="EUR"),
            lambda value: value["postings"][0].update(amount=101),
            lambda value: value["postings"].reverse(),
        ]
        for change in changes:
            conflicting = copy.deepcopy(original)
            change(conflicting)
            with self.assert_error("idempotency_conflict", "t1"):
                self.ledger.post([conflicting])
        self.assertEqual(len(self.ledger.journal()), 1)
        self.assertEqual(self.ledger.balance("cash"), 100)

    def test_mixed_retry_and_new_transactions_preserve_input_order(self):
        first = self.ledger.post([tx("a", 100)])[0]
        old_retry = tx("a", 100)
        new = tx("b", 40)
        receipts = self.ledger.post([new, old_retry])
        self.assertEqual([r["id"] for r in receipts], ["b", "a"])
        self.assertEqual(receipts[1], first)
        self.assertEqual(receipts[0]["sequence"], 2)

    def test_extra_reverses_input_field_is_ignored(self):
        value = tx("sale", 100)
        value["reverses"] = "nonexistent"
        receipt = self.ledger.post([value])[0]
        self.assertIsNone(receipt["reverses"])
        # An ordinary post with an extra field does not consume reversal rights.
        refund = self.ledger.reverse("sale", "refund")
        self.assertEqual(refund["reverses"], "sale")

    def test_validation_precedence(self):
        # Posting 0 is checked before posting 1; account checks precede the
        # whole-transaction duplicate-account and balance checks.
        value = tx("multi", first="missing", second="missing", other=-100)
        value["postings"][0]["amount"] = 0
        with self.assert_error("zero_amount", "multi", 0, "missing"):
            self.ledger.post([value])
        value["postings"][0]["amount"] = 100
        with self.assert_error("unknown_account", "multi", 0, "missing"):
            self.ledger.post([value])

    def test_reversal_negates_every_posting_and_works_on_frozen_account(self):
        original = self.ledger.post([tx("sale", 125)])[0]
        self.ledger.set_status("cash", "frozen")
        reversal = self.ledger.reverse("sale", "refund")
        self.assertEqual(reversal["reverses"], "sale")
        self.assertEqual(reversal["sequence"], 2)
        self.assertEqual(reversal["postings"], [
            {"account": "cash", "amount": -125},
            {"account": "revenue", "amount": 125},
        ])
        self.assertEqual(self.ledger.balance("cash"), 0)
        self.assertEqual(self.ledger.get("sale"), original)

    def test_reversal_idempotency_and_single_reversal_rule(self):
        self.ledger.post([tx("sale", 125)])
        refund = self.ledger.reverse("sale", "refund")
        self.assertEqual(self.ledger.reverse("sale", "refund"), refund)
        self.assertEqual(len(self.ledger.journal()), 2)
        with self.assert_error("already_reversed", "sale"):
            self.ledger.reverse("sale", "second-refund")
        self.ledger.post([tx("ordinary", 10)])
        with self.assert_error("idempotency_conflict", "refund"):
            self.ledger.reverse("ordinary", "refund")
        with self.assert_error("idempotency_conflict", "refund"):
            self.ledger.post([tx("refund", 999)])
        with self.assert_error("unknown_transaction", "absent"):
            self.ledger.reverse("absent", "x")

    def test_reverse_a_reversal(self):
        self.ledger.post([tx("sale", 80)])
        refund = self.ledger.reverse("sale", "refund")
        corrected = self.ledger.reverse("refund", "reissue")
        self.assertEqual(corrected["reverses"], "refund")
        self.assertEqual(corrected["postings"], tx("sale", 80)["postings"])
        self.assertEqual(corrected["sequence"], 3)
        self.assertEqual(self.ledger.balance("cash"), 80)
        self.assertEqual(refund["id"], "refund")


class _ErrorContext:
    def __init__(self, test, code, transaction_id, posting_index, account):
        self.test = test
        self.expected = (code, transaction_id, posting_index, account)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            raise AssertionError(f"expected LedgerError {self.expected[0]}, nothing raised")
        if not issubclass(exc_type, LedgerError):
            return False
        code, transaction_id, posting_index, account = self.expected
        actual = (exc.code, exc.transaction_id, exc.posting_index, exc.account)
        self.test.assertEqual(exc.code, code, actual)
        if transaction_id is not None:
            self.test.assertEqual(exc.transaction_id, transaction_id, actual)
        if posting_index is not None:
            self.test.assertEqual(exc.posting_index, posting_index, actual)
        if account is not None:
            self.test.assertEqual(exc.account, account, actual)
        return True


if __name__ == "__main__":
    unittest.main()