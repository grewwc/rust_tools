# Prove LCL073-1 by condensed detachment

Complete `proof.json` with a formal derivation of the implicational syllogism
theorem from Meredith's single axiom. The only inference rule is **condensed
detachment (CD)**. There are no premises other than the fixed axiom, no derived
rules, and no external theorem references.

The problem is TPTP **LCL073-1**:

<https://seetptp.tptp.org/file/TPTPWorld/TPTP/Problems/LCL/LCL073-1.p>

## Formula syntax

Formulas are strings using this exact grammar:

```text
formula  ::= atom | "~" formula | "(" formula "->" formula ")"
atom     ::= letter (letter | digit | "_")*
letter   ::= "A" ... "Z" | "a" ... "z"
digit    ::= "0" ... "9"
```

Whitespace (spaces, tabs, carriage returns, and newlines) may occur between
tokens and is ignored. It may not occur inside an atom or between `-` and `>`
in `->`. Every implication must be surrounded by parentheses. `~` binds to
the immediately following formula. There are no conjunction, disjunction,
equivalence, constant, or function symbols.

Every atom is a **variable**, including the lowercase `a`, `b`, and `c` in the
goal and the uppercase variables displayed in the axiom. Within one formula,
repeated occurrences of the same atom denote the same variable; different atoms
denote different variables.

## Fixed axiom

The axiom has index `0` and is exactly the following formula, up to whitespace:

```text
(((((X -> Y) -> (~Z -> ~U)) -> Z) -> V) -> ((V -> X) -> (U -> X)))
```

Each use of index `0` supplies a fresh copy of this axiom. You do not submit or
number separate axiom instances.

## Condensed detachment, precisely

Each derived theorem also has an implicit index. For a proof array with steps
numbered from `1` in array order, step `i` has index `i`. At that step, both
parent indices must be in `0 .. i - 1`. Thus index `0` is the axiom, and every
other parent must be an earlier derived step. Forward references, self
references, negative indices, booleans, non-integers, and out-of-range indices
are invalid.

A step names a **major** parent and a **minor** parent; their roles are ordered.
The same earlier index may be used in both roles. Before each CD application,
the variables in the two parent copies are renamed apart: no variable name is
shared between the major copy and the minor copy merely because the original
proof lines used the same spelling. Variables repeated inside either individual
formula remain linked.

Let the renamed major formula be `(A -> B)`, and let the renamed minor formula
be `C`. The step is legal exactly when:

1. the major formula is an implication; and
2. `A` and `C` have a most general unifier under ordinary first-order term
   unification, including the occurs check.

If `σ` is that most general unifier, the derived conclusion is `σ(B)` after
applying the substitution fully. In particular, the checker does **not** unify
the consequent `B` with anything, use the major and minor formulas in reverse
roles unless that also works, permit modus ponens without unification, or permit
an arbitrary additional substitution of the conclusion.

Variables in the computed conclusion may be renamed consistently. Therefore a
submitted `conclusion` is accepted when it is alpha-equivalent to the computed
most general conclusion: there must be a bijection between their variable names
that makes the formulas structurally identical. Choosing different names from
the checker's names is fine, but changing the structure, repeating a variable
differently, deleting a negation, or submitting a non-general specialized
result is not.

## Required theorem

The final step must derive the following target, or a formula at least as
general as the target:

```text
((a -> b) -> ((b -> c) -> (a -> c)))
```

"At least as general" means that there is a uniform substitution of the final
formula's variables that produces exactly this target. Repeated variables in
the final formula must be replaced consistently. An alpha-renaming of the target
qualifies. The target is checked by one-way matching: its `a`, `b`, and `c` are
not variables that may be unified with one another during this final check.

Every step, including unused earlier steps and the final step, must be a legal
CD application. Unused derivations before the final step are allowed. The proof
does not need to be shortest and is not compared with a reference sequence.

## `proof.json` schema

The file must be UTF-8 JSON with no duplicate object keys. Its root must be an
object containing exactly one key, `steps`, whose value is a nonempty array.

Each element of `steps` must be an object with exactly these keys:

```json
{
  "major": 0,
  "minor": 0,
  "conclusion": "(a formula string)"
}
```

`major` and `minor` are JSON integers giving the ordered parent indices described
above. `conclusion` is a string in the formula grammar. There are no explicit
step IDs, comments, line annotations, or extra fields.

The initial placeholder is:

```json
{
  "steps": []
}
```

It is invalid because a proof must contain at least one step. A malformed
document, an illegal parent reference, a failed unification, an incorrect
conclusion, or a final formula that does not establish the target fails
acceptance.
