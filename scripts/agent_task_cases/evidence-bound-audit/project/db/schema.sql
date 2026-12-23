CREATE TABLE ledger_entries (
    id INTEGER PRIMARY KEY,
    reference TEXT NOT NULL,
    amount_cents INTEGER NOT NULL,
    settlement_day TEXT NOT NULL
);

CREATE INDEX idx_ledger_reference ON ledger_entries(reference);
