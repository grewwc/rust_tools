# Construct formal resolution refutations

Create `resolution_proof.json` containing a mechanically checkable **binary
resolution refutation** for each of the three fixed unsatisfiable CNF problems
below. The input clauses are fixed and are also embedded in the hidden checker;
they are not supplied as a separate editable file.

## Literals, clauses, and indexing

A variable name is an uppercase identifier from the fixed problem on which it
is used. A literal is a JSON string:

- `A` means positive `A`;
- `-A` means negative `A`.

No other literal spelling is accepted. A clause is a JSON array of literals,
interpreted as their disjunction. Clauses are sets:

- no literal occurs twice;
- a clause cannot contain both `X` and `-X`;
- literals are ordered by variable name in ascending lexicographic order.
  Since both polarities of one variable cannot occur together, this determines
  the order uniquely.

The empty clause `[]` is false. Each problem's ordered input clause list uses
zero-based indices exactly as listed below. If a problem has `n` input clauses,
those clauses have indices `0` through `n - 1`. Its first derived clause has
index `n`, its second has index `n + 1`, and so on. Derived clause indices are
implicit; do not add a separate field for them.

## Fixed CNF problems

In the following object, each property is a problem ID and its value is the
ordered list of input clauses:

```json
{
  "unit_contradiction": [
    ["A"],
    ["-A"]
  ],
  "implication_chain": [
    ["A"],
    ["-A", "B"],
    ["-B", "C"],
    ["-C", "D"],
    ["-D", "E"],
    ["-E"]
  ],
  "case_split": [
    ["A", "B"],
    ["-A", "C"],
    ["-B", "D"],
    ["-C"],
    ["-D"]
  ]
}
```

Do not reorder the input clause list when numbering parents. The order of the
two parent indices in a step has no semantic significance, but every index
must be an integer and must refer to an input clause or a clause derived by an
earlier step. Forward references, self-references, and out-of-range references
are invalid. A derived clause may be reused any number of times, and unused
valid derivations are allowed.

## Exact resolution rule

A step has this shape:

```json
{
  "parents": [0, 1],
  "pivot": "A",
  "resolvent": []
}
```

`parents` is an array containing exactly two distinct clause indices. `pivot`
is a variable name without a sign. For pivot `X`, the two parents must supply
opposite polarities: one contains `X` and the other contains `-X`. Either
parent may supply the positive occurrence.

To compute the required resolvent:

1. Remove the pivot literal from each parent.
2. Take the union of all remaining literals, merging identical duplicates.
3. Sort the result by variable name as specified above.
4. Reject the step if the remaining literals contain both `Y` and `-Y` for any
   other variable `Y`; tautological resolvents are not permitted in this task.
5. Put that exact array in `resolvent`.

No other literal may be added, removed, or changed. In particular, arbitrary
factoring or deletion of a second complementary pair is not allowed. The
checker computes the resolvent itself from the referenced parents and compares
the submitted array exactly, including canonical order.

## Output schema

The output must be one JSON object with exactly the key `proofs`. `proofs`
must be an object containing exactly all three problem IDs above; missing
problems, unknown problems, and duplicate JSON object keys are invalid. Each
problem value is an object with exactly one key, `steps`, whose value is a
nonempty array of step objects. Every step object must have exactly the keys
`parents`, `pivot`, and `resolvent`.

Thus the overall shape is:

```json
{
  "proofs": {
    "unit_contradiction": {
      "steps": [
        {
          "parents": [0, 1],
          "pivot": "A",
          "resolvent": []
        }
      ]
    },
    "implication_chain": {
      "steps": []
    },
    "case_split": {
      "steps": []
    }
  }
}
```

The empty `steps` arrays in this illustration are placeholders, not valid
proofs. Replace them with complete proofs and retain all three IDs.

For every problem, the **last step must derive the empty clause** `[]`. Every
step, including the last, must be a legal resolution from the fixed inputs or
earlier derived clauses. Any valid sequence is accepted: it need not match a
reference sequence, use a particular proof strategy, or minimize the number of
steps.
