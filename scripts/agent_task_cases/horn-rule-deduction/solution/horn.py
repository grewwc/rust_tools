"""Deterministic propositional Horn-rule deduction with canonical proofs."""


class HornError(ValueError):
    def __init__(self, code, path=None, rule_id=None, fact=None):
        super().__init__(code)
        self.code = code
        self.path = path
        self.rule_id = rule_id
        self.fact = fact


def _valid_fact(value):
    return isinstance(value, str) and bool(value)


def _validate(facts, rules):
    if not isinstance(facts, list):
        raise HornError("invalid_facts", "facts")

    given = set()
    for index, fact in enumerate(facts):
        path = f"facts[{index}]"
        if not _valid_fact(fact):
            raise HornError("invalid_fact", path, fact=fact)
        if fact in given:
            raise HornError("duplicate_fact", path, fact=fact)
        given.add(fact)

    if not isinstance(rules, list):
        raise HornError("invalid_rules", "rules")

    checked_rules = []
    rule_ids = set()
    required_keys = {"id", "head", "body"}

    for index, rule in enumerate(rules):
        rule_path = f"rules[{index}]"
        if not isinstance(rule, dict) or set(rule) != required_keys:
            raw_id = None
            if isinstance(rule, dict):
                raw_id = rule.get("id")
            raise HornError("invalid_rule", rule_path, rule_id=raw_id)

        rule_id = rule["id"]
        if not _valid_fact(rule_id):
            raise HornError("invalid_rule_id", f"{rule_path}.id", rule_id=rule_id)

        head = rule["head"]
        if not _valid_fact(head):
            raise HornError(
                "invalid_head", f"{rule_path}.head", rule_id=rule_id, fact=head
            )

        body = rule["body"]
        if not isinstance(body, list):
            raise HornError("invalid_body", f"{rule_path}.body", rule_id=rule_id)

        body_facts = set()
        for body_index, body_fact in enumerate(body):
            body_path = f"{rule_path}.body[{body_index}]"
            if not _valid_fact(body_fact):
                raise HornError(
                    "invalid_body_fact", body_path, rule_id=rule_id, fact=body_fact
                )
            if body_fact in body_facts:
                raise HornError(
                    "duplicate_body_fact",
                    body_path,
                    rule_id=rule_id,
                    fact=body_fact,
                )
            body_facts.add(body_fact)

        if rule_id in rule_ids:
            raise HornError(
                "duplicate_rule_id", f"{rule_path}.id", rule_id=rule_id
            )
        rule_ids.add(rule_id)
        checked_rules.append({"id": rule_id, "head": head, "body": body})

    return given, checked_rules


def _given_proof(fact):
    return {"fact": fact, "rule": None, "premises": []}


def _copy_proof(proof):
    return {
        "fact": proof["fact"],
        "rule": proof["rule"],
        "premises": [_copy_proof(child) for child in proof["premises"]],
    }


def deduce(facts, rules):
    """Return the sorted least fixed point and its canonical proof trees."""
    known, checked_rules = _validate(facts, rules)
    proofs = {fact: _given_proof(fact) for fact in known}
    ordered_rules = sorted(checked_rules, key=lambda rule: rule["id"])

    while True:
        # Do not mutate `known` or `proofs` until every selected proof for this
        # round has been built from the start-of-round snapshot.
        selected = {}
        for rule in ordered_rules:
            head = rule["head"]
            if head in known:
                continue
            if all(body_fact in known for body_fact in rule["body"]):
                # Rules are visited by ascending ID, so the first candidate for
                # a newly derived head is the required same-round winner.
                selected.setdefault(head, rule)

        if not selected:
            break

        new_proofs = {}
        for head, rule in selected.items():
            premises = [
                proofs[body_fact]
                for body_fact in sorted(rule["body"])
            ]
            new_proofs[head] = {
                "fact": head,
                "rule": rule["id"],
                "premises": premises,
            }

        for head, proof in new_proofs.items():
            known.add(head)
            proofs[head] = proof

    ordered_facts = sorted(known)
    return {
        "facts": ordered_facts,
        "proofs": {
            fact: _copy_proof(proofs[fact]) for fact in ordered_facts
        },
    }
