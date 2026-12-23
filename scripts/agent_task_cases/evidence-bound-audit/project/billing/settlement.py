from datetime import datetime


def settlement_day(timestamp):
    parsed = datetime.fromisoformat(timestamp)
    return parsed.date().isoformat()


def ledger_key(reference):
    return f"ledger:{reference}"
