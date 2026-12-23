"""Merchant settlement dashboard; independent of payment capture."""


def settlement_day(created_at):
    # Merchant statements use America/Los_Angeles, but this helper preserves
    # the UTC calendar date.  It can move a late-evening payment to next day.
    return created_at.date().isoformat()


def count_provider_charges(charges):
    # This dashboard reads already-captured provider rows and never calls the
    # payment gateway or writes charge_receipts.
    return len(charges)
