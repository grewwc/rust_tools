# Construct Hilbert-style proofs of classical theorems

Complete `proof.json` with formal derivations of **two** classical propositional
theorems. There are no assumptions, premises, or previously proved theorems:
every line must be an axiom instance or follow from earlier lines by modus
ponens. The two derivations are independent, so neither can use a line from the
other.

## Formula syntax

Formulas are strings using this exact grammar:

```text
formula  ::= atom | "~" formula | "(" formula "->" formula ")"
atom     ::= letter (letter | digit | "_")*
letter   ::= "A" ... "Z" | "a" ... "z"
digit    ::= "0" ... "9"
```

Thus atoms are ASCII identifiers beginning with a letter. `~` is negation and
`->` is implication. Spaces, tabs, carriage returns, and newlines may occur
between tokens and are ignored; they may not occur inside an atom or inside the
two characters `->`. No other whitespace or punctuation is allowed.

Every implication must have parentheses around the whole implication. Negation
applies to the immediately following formula. For example, these are valid:

```text
P
~~P
(P -> Q)
~(P -> Q)
((P -> Q) -> (~R -> P))
```

These are invalid:

```text
P -> Q
(P -> Q
(P & Q)
1P
```

## Axiom schemas and inference rule

The only axioms are the following three schemas:

```text
K: (A -> (B -> A))
S: ((A -> (B -> C)) -> ((A -> B) -> (A -> C)))
R: ((~B -> ~A) -> ((~B -> A) -> B))
```

Here `A`, `B`, and `C` are metavariables, not object-language atoms. An axiom
instance is obtained by replacing every occurrence of each metavariable in one
schema with the same formula. Different metavariables may be replaced by the
same formula, and different lines may use different substitutions.

The only inference rule is **modus ponens (MP)**: from two earlier formulas

```text
A       (A -> B)
```

infer `B`. The two earlier formulas may occur in either order, and both must
occur strictly before the new line. MP does not permit simultaneous substitution
in its premises; the antecedent `A` and the whole implication must match the
earlier formulas exactly after whitespace normalization.

A line may be an axiom instance even if it could also be derived by MP. No other
axioms, derived rules, deduction theorem, or external theorem references are
allowed. In particular, a formula cannot be repeated as a new line unless that
new line is independently an axiom instance or an MP consequence.

## Required theorems

Use uppercase `P` and `Q` as ordinary object-language atoms.

1. Under the proof name `double_negation_elimination`, prove:

   ```text
   (~~P -> P)
   ```

2. Under the proof name `peirce_law`, prove Peirce's law:

   ```text
   (((P -> Q) -> P) -> P)
   ```

Each proof is checked independently. The last line of each proof must be exactly
its required theorem, modulo insignificant whitespace. Earlier lines may
include unused valid steps, provided every line is separately justified.

## `proof.json` schema

The file must be valid UTF-8 JSON with no duplicate object keys. Its root must
be an object containing exactly the key `proofs`. The `proofs` object must contain
exactly the keys `double_negation_elimination` and `peirce_law`. Each value must
be a nonempty JSON array of strings, and each string must be a formula in the
grammar above. No other keys, line annotations, comments, or line-number fields
are permitted.

Shape:

```json
{
  "proofs": {
    "double_negation_elimination": [
      "first formula",
      "later formula"
    ],
    "peirce_law": [
      "first formula",
      "later formula"
    ]
  }
}
```

Array order is proof order. For each array, the verifier:

1. parses every formula and rejects syntax errors or non-string entries;
2. checks every line in order as either a uniform-substitution instance of K,
   S, or R, or an MP consequence of two earlier lines;
3. requires the final parsed formula to equal that proof's target.

Formula equality is structural and ignores only insignificant whitespace. The
verifier does **not** compare your proof with a reference, require a particular
length, or require the shortest proof. Any proof satisfying these rules is
accepted, including proofs with different valid steps or extra unused axioms
before the final line. A malformed document, an unjustified line, or a wrong
final theorem fails the task.
