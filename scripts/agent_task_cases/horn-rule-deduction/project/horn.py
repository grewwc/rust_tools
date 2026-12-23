"""Public API for the Horn deduction task. Implement the contract in task.md."""


class HornError(ValueError):
    def __init__(self, code, path=None, rule_id=None, fact=None):
        super().__init__(code)
        self.code = code
        self.path = path
        self.rule_id = rule_id
        self.fact = fact


def deduce(facts, rules):
    raise NotImplementedError("implement deterministic Horn deduction")
