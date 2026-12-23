# Construct formal resolution refutations

Create `resolution_proof.json` containing a mechanically checkable **binary
resolution refutation** for each of the two fixed unsatisfiable CNF problems
below. The input clauses are fixed and are also embedded in the hidden checker;
they are not supplied as a separate editable file. A derivation of the empty
clause proves that the corresponding CNF has no satisfying assignment.

## Problems and variable order

### `pigeonhole_4_3`

This is the standard PHP(4,3) instance: four pigeons and three holes. Variable
`pihj` means that pigeon `i` is assigned to hole `j`. The first four clauses
require every pigeon to occupy at least one hole. For each hole, the remaining
six clauses for that hole forbid every pair of pigeons from sharing it. There
are 12 variables and 22 input clauses.

The canonical variable order is exactly:

```text
p1h1, p1h2, p1h3, p2h1, p2h2, p2h3,
p3h1, p3h2, p3h3, p4h1, p4h2, p4h3
```

### `odd_xor_cycle_7`

This is a parity contradiction over seven Boolean variables. The equations
`a XOR b = 1`, `b XOR c = 1`, ..., `f XOR g = 1`, and `g XOR a = 1` each mean
that their two variables have opposite values. Each equation is encoded by the
two clauses that forbid `00` and `11`. XORing all seven equations cancels every
variable on the left, while the right-hand side is `1`, so the system is
unsatisfiable. There are 7 variables and 14 input clauses.

The canonical variable order is exactly:

```text
a, b, c, d, e, f, g
```

## Literals and clauses

A literal is a JSON string. For a variable `X`:

- `X` means positive `X`;
- `-X` means negative `X`.

No other literal spelling or variable is accepted. A clause is a JSON array of
literals interpreted as their disjunction. Clauses are treated as sets, and the
following requirements apply to input and derived clauses alike:

- no literal occurs twice;
- a clause cannot contain both `X` and `-X`;
- every literal is ordered by its variable's position in that problem's
  canonical variable order above. Since both polarities of one variable cannot
  occur together, this determines the order uniquely.

The empty clause `[]` is false.

## Ordered input clause tables

Do not reorder either input list. Each property in the following object is a
problem ID, and each value is that problem's **ordered** list of input clauses.
The array position within the list is its zero-based input index.

```json
{
  "pigeonhole_4_3": [
    ["p1h1", "p1h2", "p1h3"],
    ["p2h1", "p2h2", "p2h3"],
    ["p3h1", "p3h2", "p3h3"],
    ["p4h1", "p4h2", "p4h3"],
    ["-p1h1", "-p2h1"],
    ["-p1h1", "-p3h1"],
    ["-p1h1", "-p4h1"],
    ["-p2h1", "-p3h1"],
    ["-p2h1", "-p4h1"],
    ["-p3h1", "-p4h1"],
    ["-p1h2", "-p2h2"],
    ["-p1h2", "-p3h2"],
    ["-p1h2", "-p4h2"],
    ["-p2h2", "-p3h2"],
    ["-p2h2", "-p4h2"],
    ["-p3h2", "-p4h2"],
    ["-p1h3", "-p2h3"],
    ["-p1h3", "-p3h3"],
    ["-p1h3", "-p4h3"],
    ["-p2h3", "-p3h3"],
    ["-p2h3", "-p4h3"],
    ["-p3h3", "-p4h3"]
  ],
  "odd_xor_cycle_7": [
    ["a", "b"],
    ["-a", "-b"],
    ["b", "c"],
    ["-b", "-c"],
    ["c", "d"],
    ["-c", "-d"],
    ["d", "e"],
    ["-d", "-e"],
    ["e", "f"],
    ["-e", "-f"],
    ["f", "g"],
    ["-f", "-g"],
    ["a", "g"],
    ["-a", "-g"]
  ]
}
```

## Parent indices and implicit derived-clause numbering

For a problem with `n` input clauses, the fixed inputs have indices `0` through
`n - 1`. Its first **step** derives clause index `n`, its second step derives
index `n + 1`, and so on. Derived indices are implicit; do not add an ID or
index field to a step.

At zero-based step position `i`, every parent index must refer to an input
clause or to a clause derived by an earlier step. Thus the valid index range is
`0` through `n + i - 1`. Forward references, self-references, references to the
current step's output, negative indices, and out-of-range indices are invalid.
The two parent indices must be distinct. The order of the two parents has no
semantic significance, so `[j, k]` and `[k, j]` are equivalent. A derived
clause may be reused any number of times, and unused valid derivations are
allowed. If the same clause is derived by two different steps, those steps
still receive their separate implicit indices.

## Exact binary resolution rule

A step has this shape:

```json
{
  "parents": [0, 4],
  "pivot": "p1h1",
  "resolvent": ["p1h2", "p1h3", "-p2h1"]
}
```

`parents` contains exactly two distinct clause indices. `pivot` is a variable
name without a sign. For pivot `X`, one parent must contain `X` and the other
must contain `-X`. Either parent may supply the positive occurrence.

To compute the required resolvent:

1. Remove the pivot literal from each parent.
2. Take the union of all remaining literals, merging identical duplicates.
3. Sort the result by this problem's canonical variable order.
4. Reject the step if the remaining literals contain both `Y` and `-Y` for any
   other variable `Y`. Tautological resolvents are forbidden.
5. Put that exact array in `resolvent`.

No other literal may be added, removed, or changed. Arbitrary factoring,
deletion of another complementary pair, or resolution on multiple pivots is not
allowed. The checker recomputes the resolvent from the referenced clauses and
compares the submitted array exactly, including canonical order.

## Exact output schema

The output must be one JSON object with exactly the key `proofs`. `proofs` must
be an object containing exactly both problem IDs above:
`pigeonhole_4_3` and `odd_xor_cycle_7`. Missing IDs, unknown IDs, and duplicate
JSON object keys are invalid.

Each problem value is an object with exactly one key, `steps`, whose value is a
nonempty array. Every step object must have exactly the keys `parents`, `pivot`,
and `resolvent`. `parents` must be an array of exactly two JSON integers (not
Booleans), `pivot` must be a string, and `resolvent` must be a clause array.

The overall skeleton is:

```json
{
  "proofs": {
    "pigeonhole_4_3": {
      "steps": []
    },
    "odd_xor_cycle_7": {
      "steps": []
    }
  }
}
```

The empty `steps` arrays in this skeleton are placeholders, not valid proofs.
Replace them with complete legal sequences. For every problem, the **last
step** must derive the empty clause `[]`, and every step including the last
must be legal.

Any valid resolution refutation is accepted. It need not match a reference
sequence, use a particular proof strategy, have a particular total length, or
be shortest.
