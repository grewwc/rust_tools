# Construct intuitionistic proofs and Kripke countermodels

Complete `proof.json` with a certificate for **each of six fixed propositional
formulas**. Every target can be handled independently. For each target, choose
exactly one of:

- a formal proof in the intuitionistic sequent calculus below, or
- a finite rooted Kripke countermodel in which the root does **not** force the
  target.

The verifier checks the certificate itself. It has no hidden list saying which
targets are theorems, and it does not compare against a reference proof or
model. A mathematically valid certificate of either kind is accepted. In
particular, a supposed proof of a non-theorem or a supposed countermodel of a
theorem is rejected by the rules/semantics rather than by a label lookup.

Do not use excluded middle, double-negation elimination, Peirce's law as an
axiom, or any other classical-only principle. No external theorem references,
proof search programs, or implementation files are required: the submission is
only JSON.

## Required target IDs and formulas

| Target ID | Formula |
|---|---|
| `double_negated_excluded_middle` | `~~(P | ~P)` |
| `peirce_antecedent_double_negation` | `(((P -> Q) -> P) -> ~~P)` |
| `disjunction_of_implications_intro` | `(((P -> Q) | (P -> R)) -> (P -> (Q | R)))` |
| `excluded_middle` | `(P | ~P)` |
| `implication_over_disjunction_converse` | `((P -> (Q | R)) -> ((P -> Q) | (P -> R)))` |
| `peirce_law` | `(((P -> Q) -> P) -> P)` |

The target goal in a proof and the formula evaluated in a countermodel must be
exactly the listed formula after parsing.

## Formula syntax

Formulas are strings with this grammar:

```text
formula  ::= "FALSE" | atom | "~" formula | "(" formula "->" formula ")"
           | "(" formula "|" formula ")"
atom     ::= letter (letter | digit | "_")*
letter   ::= "A" ... "Z" | "a" ... "z"
digit    ::= "0" ... "9"
```

`FALSE` is the intuitionistic falsum constant, not an atom. `~A` is negation
sugar for `(A -> FALSE)`; the two spellings have identical meaning. Thus `~P`
and `(P -> FALSE)` are interchangeable everywhere, including contexts.

`->` is implication and `|` is disjunction. Every binary implication or
disjunction must be enclosed in its own pair of parentheses. `~` applies to the
immediately following formula. There are no conjunction, equivalence, or
universal-quantifier syntax.

Spaces, tabs, carriage returns, and newlines may occur between tokens and are
ignored. They may not occur inside an atom, inside `FALSE`, or inside `->`.
Other whitespace, comments, and punctuation are invalid. For example, `P`,
`~~P`, `(P -> Q)`, `~(P | Q)`, and `((P -> Q) | R)` are valid; `P -> Q`,
`(P & Q)`, and `1P` are invalid.

## JSON document schema

The file must be UTF-8 JSON without duplicate object keys, comments, trailing
commas, NaN, or infinity. The root object has exactly one key, `certificates`.
Its value is an object containing exactly the six target IDs above.

Each certificate is one of these two shapes:

```json
{
  "kind": "proof",
  "tree": {}
}
```

```json
{
  "kind": "countermodel",
  "model": {
    "root": "world_id",
    "worlds": []
  }
}
```

No additional certificate, node, world, or root-document keys are allowed.
World IDs must match the atom identifier syntax and must be unique.

## Proof trees

A proof node represents a sequent `Γ ⊢ C`. Its common fields are:

```json
{
  "rule": "rule_name",
  "context": ["formula", "..."],
  "goal": "formula",
  "premises": []
}
```

`context` is the array of formulas in `Γ`. Array order is irrelevant, but the
same formula may not occur twice in one context. Contexts are treated as **sets**;
in the rules below, `Γ, A` means `Γ ∪ {A}`. Every node explicitly writes its
own complete context and goal, and these must exactly match the conclusion and
the parent's expected premise sequent. This prevents an inner branch from
silently using an assumption discharged by another branch.

`premises` is an array of nested proof nodes. Its length and order are fixed by
the rule. There are no node IDs, labels, forward references, or shared
references: the JSON nesting itself is the finite proof tree. Unused assumptions
may remain in `Γ`, but the root context must be empty.

For `imp_elim` and `or_elim` only, the node also has a `major` string containing
the principal implication or disjunction. It must occur in that node's context
and determine `A` and `B` below. The complete rule set follows.

### `axiom`

- Premises: none.
- Side condition: the goal `A` is present in `Γ`.
- Conclusion: `Γ ⊢ A`.

This is the only assumption rule. An atom or a compound formula may be used,
provided that exact formula is in the context. In particular, a leaf with goal
`P` and context `[]` is invalid.

### `false_elim`

- Premise: `Γ ⊢ FALSE`.
- Conclusion: `Γ ⊢ C` for any goal `C`.

This is intuitionistic ex falso. It is not double-negation elimination.

### `imp_intro`

- Conclusion: `Γ ⊢ (A -> B)`.
- One premise, in this order: `Γ, A ⊢ B`.

This is implication introduction and discharges `A` by removing it from the
parent context when appropriate. Because contexts are sets, if `A` was already
present in `Γ`, the premise context is simply the same set.

### `imp_elim`

- Required extra field: `"major": "(A -> B)"`, with that implication in `Γ`.
- Conclusion: `Γ ⊢ C`.
- Premises, in order:
  1. `Γ ⊢ A`
  2. `Γ, B ⊢ C`

The major implication remains available in both premise contexts. This rule
combines implication elimination with a subordinate derivation of `C` from the
resulting `B`; it does not allow deriving `B` and then using it in an unrelated
sibling branch.

### `or_intro_left`

- Conclusion: `Γ ⊢ (A | B)`.
- One premise: `Γ ⊢ A`.

### `or_intro_right`

- Conclusion: `Γ ⊢ (A | B)`.
- One premise: `Γ ⊢ B`.

### `or_elim`

- Required extra field: `"major": "(A | B)"`, with that disjunction in `Γ`.
- Conclusion: `Γ ⊢ C`.
- Premises, in order:
  1. `Γ, A ⊢ C`
  2. `Γ, B ⊢ C`

Both branches must prove the same goal `C`. An assumption introduced in the
`A` branch is not present in the `B` branch unless it was already in `Γ`, and
neither branch-local assumption flows into nodes outside this elimination.

For every target, the root proof node must have `context: []` and that target's
formula as its goal. Any finite, well-formed tree using only these rules is
accepted, regardless of its shape or whether it resembles the reference.

## Finite rooted Kripke countermodels

A model has exactly `root` and `worlds`. Each world object has exactly:

```json
{
  "id": "u",
  "atoms": ["P", "Q"],
  "edges": ["v"]
}
```

`atoms` lists the propositional atoms forced at that world. It must contain
unique atom names only; `FALSE`, compound formulas, and duplicates are invalid.
Atoms not listed at a world are not forced there. Extra atoms unrelated to the
target are allowed.

`edges` lists outgoing directed edges to existing world IDs. Duplicate edges
are invalid. Let `w ≤ v` mean that `v` is `w` itself or is reachable from `w` by
one or more listed edges. The checker computes this reflexive transitive
closure and requires it to be a partial order:

- reflexivity and transitivity come from the closure;
- antisymmetry requires that two distinct worlds cannot reach each other.

The specified root must reach every world. Atomic assignments must be monotone:
if `P` is assigned at `w` and `w ≤ v`, then `P` must also be assigned at `v`.
Violating monotonicity rejects the model even if the root appears not to force
the target.

For each world `w`, forcing is defined recursively:

- `w ⊩ FALSE` is always false.
- `w ⊩ P` for an atom `P` exactly when `P` is in `w.atoms`.
- `w ⊩ (A | B)` exactly when `w ⊩ A` or `w ⊩ B`.
- `w ⊩ (A -> B)` exactly when **for every `v` with `w ≤ v`**, if `v ⊩ A`, then
  `v ⊩ B`. This includes `w` itself and every reachable future world, not just
  outgoing-edge targets or the current world.
- Since `~A` is `(A -> FALSE)`, `w ⊩ ~A` exactly when no `v ≥ w` forces `A`.

The model is a countermodel precisely when the root does **not** force the
target formula. It is not necessary for the root to force the target's negation,
and the verifier does not impose that stronger condition. A model in which the
root forces the target is rejected.

## Representation limits

These are finite-input safety limits, not additional logical rules: at most
1,000,000 characters of JSON, formula nesting depth 80, proof depth 180, 5,000
proof nodes, and 32 worlds. Formula depth counts nested parser constructs. The
reference certificates are comfortably within these bounds.

A missing target, malformed JSON or formula, unknown field, bad context,
unjustified rule, wrong branch premise, non-monotone assignment, cyclic/unrooted
order, unknown world, or failure of the root countermodel condition makes the
whole submission fail. There are no hidden fields or additional secret checks.
