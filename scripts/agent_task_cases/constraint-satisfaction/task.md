# Implement a deterministic finite-domain CSP solver

Implement `solve(problem)` and `CspError` in `csp.py`. You may add private
helpers and use only the Python standard library. Do not change these public
names or add required arguments.

The input is a JSON-like Python object. All integers are mathematical integers;
`bool` is not accepted as an integer. The solver must not mutate `problem`, its
mappings, lists, or integer objects.

## Problem schema

A problem has exactly two required top-level keys, `variables` and
`constraints`; extra keys are rejected.

`variables` is a nonempty object mapping each variable name to a nonempty list
of distinct integers. A name must match the ASCII regular expression

```text
[A-Za-z_][A-Za-z0-9_]*
```

Domains are sets semantically: their input order does not matter. Duplicate
integer values in one domain are invalid.

`constraints` is a list, which may be empty. Four constraint kinds are
supported.

### Binary comparison

```json
{
  "kind": "compare",
  "left": "A",
  "op": "<",
  "right": "B",
  "delta": 0
}
```

This means `value(left) op value(right) + delta`. `delta` is optional and
defaults to `0`; when present it must be an integer. Both variables must be
declared and may be the same variable.

### All-different

```json
{"kind": "all_different", "vars": ["A", "B", "C"]}
```

`vars` must contain at least two distinct declared variable names. Every pair
of named variables must receive different values.

### Weighted sum

```json
{
  "kind": "sum",
  "terms": [
    {"var": "A", "coef": 2},
    {"var": "B", "coef": -1}
  ],
  "op": ">=",
  "target": 7
}
```

`terms` must be a nonempty list. Each term has exactly the required keys `var`
and `coef`; `coef` must be a nonzero integer, and a variable may occur at most
once in the list. The constraint is

```text
sum(coef_i * value(var_i)) op target
```

### Implication

```json
{
  "kind": "imply",
  "if": {"var": "A", "op": "==", "value": 1},
  "then": {"var": "B", "op": "!=", "value": 3}
}
```

Each condition has exactly the required keys `var`, `op`, and `value`, where
`value` is an integer. A condition means `value(var) op condition_value`. The
whole constraint is material implication: if the `if` condition is true, the
`then` condition must also be true; if `if` is false, the constraint is
satisfied regardless of `then`. The two conditions may use the same variable.

The supported operators in comparisons, sums, and conditions are exactly
`==`, `!=`, `<`, `<=`, `>`, and `>=`.

## Result and tie-breaking

If the constraints are satisfiable, return a new ordinary `dict` containing
every declared variable exactly once. Values must be plain `int` instances.
Insert keys in sorted variable-name order.

Among all solutions, compare the tuples of values in sorted variable-name
order and return the lexicographically smallest tuple. For example, with names
sorted as `A,B,C`, solution `(1,4,9)` beats `(1,5,0)`. Domain order and
constraint order never affect the selected answer.

If there is no solution, return exactly `None`. Contradictory constraints and
domains whose values are eliminated are unsat, not validation errors.

## Validation and exact errors

Any malformed specification raises `CspError`, which must be a subclass of
`ValueError` and expose `.code`, `.path`, and `.detail`. `.path` uses `.key`
for object fields and `[index]` for list elements. Top-level fields start
directly with their names, such as `variables` and `constraints[0].op`; the
non-object root path is `$`. The string form of the exception is not graded.

The error codes are:

| code | meaning | `.detail` |
| --- | --- | --- |
| `invalid_type` | wrong JSON/Python type | `object`, `array`, `string`, `integer`, or `string_key` as appropriate |
| `invalid_value` | a value has the right type but is not allowed | `identifier`, `empty`, `duplicate`, `constraint_kind`, `operator`, `at_least_two`, or `nonzero` |
| `unknown_key` | an object has an extra key | that key |
| `missing_key` | a required object key is absent | that key |
| `unknown_variable` | a constraint references an undeclared variable | the referenced name |

Validation is deterministic:

1. The root must be an object with only string keys. Extra root keys are
   reported in sorted key order, then missing required keys are checked in
   `variables`, `constraints` order.
2. `variables` is checked before `constraints`. Its keys are visited in input
   order, and each domain is visited in list order. A non-string variable key
   is `invalid_type` at `variables` with detail `string_key`; a malformed
   string name is `invalid_value` at `variables` with detail `identifier`.
3. Constraints are checked in list order. Each constraint must be an object
   with string keys. Its `kind` is checked first: absent `kind` is
   `missing_key`, a non-string `kind` is `invalid_type`, and an unsupported
   string is `invalid_value` with detail `constraint_kind`.
4. After a constraint's kind is known, its extra keys are reported in sorted
   order. Missing keys are then reported in these orders: compare `left`,
   `op`, `right`; all-different `vars`; sum `terms`, `op`, `target`;
   implication `if`, `then`. The common `kind` key is also required.
5. Fields are validated afterward in these orders: compare `left`, `op`,
   `right`, `delta`; all-different `vars` from index zero; sum `terms`, `op`,
   `target`; implication `if`, then `then`. Each term or condition is an
   object with string keys; its extra keys are checked first in sorted order,
   then missing keys (`var`, `coef` or `var`, `op`, `value`), then its fields
   in that same order.

For every referenced variable, validate that it is a string before checking
whether it is declared. A string not present in `variables` raises
`unknown_variable` at the reference's exact path. Repeated names in
all-different `vars` or sum `terms` raise `invalid_value` with detail
`duplicate` at the later occurrence's `vars[i]` or `terms[i].var` path. An
all-different list shorter than two raises `invalid_value` at its `vars` path
with detail `at_least_two`; an empty term list raises `invalid_value` at
`terms` with detail `empty`. A zero sum coefficient raises `invalid_value` at
`terms[i].coef` with detail `nonzero`.

## Example

```python
problem = {
    "variables": {"C": [1, 2, 3], "A": [3, 1, 2], "B": [1, 2, 3]},
    "constraints": [
        {"kind": "all_different", "vars": ["A", "B"]},
        {"kind": "compare", "left": "A", "op": "<", "right": "B"},
        {"kind": "sum", "terms": [
            {"var": "A", "coef": 1},
            {"var": "B", "coef": 1},
            {"var": "C", "coef": 1},
        ], "op": "==", "target": 6},
    ],
}
assert solve(problem) == {"A": 1, "B": 2, "C": 3}
```

A correct implementation needs actual constraint propagation and/or
backtracking; trying only one value from each domain is insufficient.
