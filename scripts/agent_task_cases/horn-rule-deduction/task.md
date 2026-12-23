# Implement deterministic Horn-rule deduction

Implement `deduce` and `HornError` in `horn.py`. You may add private helpers,
but do not change the public API below. The engine must use only the Python
standard library and must not mutate its inputs.

The language is **propositional, pure Horn logic**: every rule has exactly one
head and a conjunction of positive body facts. There are no variables,
functions, negations, disjunctions, or probabilistic weights.

## API and input schema

```python
deduce(facts, rules) -> dict
```

- `facts` is a list of distinct, nonempty strings. These are the given facts.
- `rules` is a list of rule objects. Every rule has exactly these three keys:

  ```python
  {"id": "rule-id", "head": "conclusion", "body": ["premise-a", "premise-b"]}
  ```

- `id`, `head`, and every body item are nonempty strings.
- `body` is a list, possibly empty, with no duplicate items. An empty body is
  an unconditional derived fact.
- Rule IDs must be distinct. Rule IDs and fact names belong to separate
  namespaces, so a rule ID may equal a fact name.
- A body may contain the rule's own head, and cycles are allowed.

Facts and rule IDs are ordered as Python strings: lexicographic by Unicode
code point, without locale-dependent normalization.

## Result shape

A successful result has exactly the top-level keys `facts` and `proofs`:

```python
{
    "facts": ["a", "b"],
    "proofs": {
        "a": {"fact": "a", "rule": None, "premises": []},
        "b": {
            "fact": "b",
            "rule": "r-ab",
            "premises": [
                {"fact": "a", "rule": None, "premises": []}
            ],
        },
    },
}
```

`facts` is the sorted list of every fact in the least fixed point, including
unused given facts. `proofs` has exactly one entry for every fact in `facts`,
inserted in the same sorted order.

Every proof node has exactly `fact`, `rule`, and `premises`:

- A given fact has `rule=None` and `premises=[]`. If a fact is present in the
  initial `facts`, its given proof is always retained, even when rules also
  derive it.
- A derived node's `fact` is its head and `rule` is the selected rule ID.
  `premises` contains the complete proof tree for every body fact.
- Premise nodes are sorted by their `fact` string, **not** retained in the
  rule's body-list order. Thus reordering a body list does not change a proof.
- Proof trees expand shared derivations separately at each occurrence. They
  are trees, not graphs. Every proof occurrence must be an independent mutable
  `dict`, with its own `premises` `list`; no two occurrences may share a
  proof-node `dict` or `premises` `list`. Mutating one occurrence must not
  affect any other occurrence or any later call to `deduce`. Because premises
  always come from an earlier round, a selected proof never contains a cycle
  even when the rule graph is cyclic.

## Exact forward-chaining and proof-selection algorithm

Compute the least fixed point in synchronous rounds:

1. Round 0 starts with all given facts and their given proofs.
2. At the start of each later round, snapshot the known fact set and its
   already selected proofs. A rule is eligible only if every body fact occurs
   in that start-of-round snapshot. Do not use facts added during the current
   round to make another rule eligible in that same round.
3. Ignore a candidate if its head was already known at the start of the round.
   For each newly derived head, consider all of its eligible candidates and
   select the candidate with the smallest rule ID. Each rule has only one head
   and one conjunctive body, so a rule contributes at most one candidate.
4. Build every selected proof using the proofs from the start-of-round
   snapshot, then add all newly selected heads simultaneously. Never replace
   an existing proof in a later round.
5. Stop after a round adds no new fact. A round with candidates whose heads
   are all already known adds nothing and terminates the computation.

Consequently, proof priority is:

1. Given status over every derived proof.
2. Earliest derivation round.
3. Smallest rule ID among rules eligible in that selected round.

A rule with a smaller ID that becomes eligible later does not replace a proof
selected in an earlier round. Multiple derivations of the same fact therefore
do not produce multiple result entries. Unreachable rules simply never fire;
given facts that no rule uses still appear in the closure and proofs.

For example, with given `a` and rules `z-b <- a`, `a-c <- b`, and `z-c <- a`,
round 1 derives both `b` and `c`; the `a-c` rule cannot use `b` until round 2,
so `c` retains its round-1 proof from `z-c`.

## Validation and errors

```python
HornError(code, path=None, rule_id=None, fact=None)
```

`HornError` subclasses `ValueError` and exposes `.code`, `.path`, `.rule_id`,
and `.fact`. The string form is not graded. `.path` is a string identifying
the input location, `.rule_id` is the rule's raw `id` value when it is present
on a rule object (even if invalid), and `.fact` is the relevant raw fact value
for fact/body errors. Unused attributes are `None`.

Validate in this order and stop at the first error:

1. If `facts` is not a `list`, raise `invalid_facts` at `facts`.
2. Check initial facts by increasing index. For an item that is not a nonempty
   string, raise `invalid_fact` at `facts[i]`. If it duplicates an earlier
   valid fact, raise `duplicate_fact` at `facts[i]`. Set `.fact` to the item.
3. If `rules` is not a `list`, raise `invalid_rules` at `rules`.
4. Check rules by increasing index. A rule that is not a dictionary, or whose
   key set is not exactly `{"id", "head", "body"}`, raises `invalid_rule` at
   `rules[i]`.
5. For that rule, in order:
   - Invalid `id`: `invalid_rule_id` at `rules[i].id`.
   - Invalid `head`: `invalid_head` at `rules[i].head`, with `.fact` set to the
     raw head.
   - `body` not a list: `invalid_body` at `rules[i].body`.
   - Check body items by increasing index. An item that is not a nonempty
     string raises `invalid_body_fact` at `rules[i].body[j]`; a duplicate of
     an earlier item in that body raises `duplicate_body_fact` at the later
     index. Both set `.fact` to the item.
   - If this fully valid rule's ID duplicates an earlier valid rule ID, raise
     `duplicate_rule_id` at `rules[i].id`.

For every rule-specific error, `.rule_id` is the raw rule `id` if that key is
present, otherwise `None`. Errors at `facts` have `.rule_id=None`. Except where
`.fact` is explicitly the raw value, `.fact=None`.

Empty `facts` and `rules` are valid and return `{"facts": [], "proofs": {}}`.
Do not add persistence, network access, or third-party dependencies.
