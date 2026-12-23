# Conway's Wizards: submit a complete elimination certificate

Construct a mechanically checked mathematical certificate in `proof.json`.
Guessing the bus number, writing a natural-language explanation, or listing
only the interesting ambiguous families is not sufficient. The checker
independently enumerates the child-age multisets and recomputes every
elimination step.

## 1. Exact puzzle semantics

The overheard conversation is:

- Wizard A: "I have a positive integral number of children, whose ages are
  positive integers, the sum of which is the number of this bus, while the
  product is my own age."
- Wizard B: "Perhaps if you told me your age and the number of your children,
  I could work out their individual ages?"
- Wizard A: "No."
- Wizard B: "Aha! Now I know how old you are!"

The following idealized conventions remove ambiguity. They are part of this
task and override any assumptions about realistic human ages or family sizes:

1. The bus number `b`, wizard A's age `a`, and the number of children `c` are
   positive integers. There is no additional upper bound on any of them.
2. The children's ages are positive integers. Repeated ages are allowed, and
   children are not labeled: two assignments differing only by permutation
   are the same **age multiset**.
3. For one candidate family `m`, its size is `c`, the sum of its ages is `b`,
   and the product of its ages is `a`.
4. For a fixed triple `(b,a,c)`, let `F(b,a,c)` be the set of all age multisets
   satisfying those three equations. If `|F(b,a,c)| = 1`, then A's age and
   child count would determine the individual ages. If `|F(b,a,c)| >= 2`,
   they would not, and A's truthful "No" is exactly the assertion that the
   actual triple belongs to the second case.
5. For each hypothesized `b`, B knows `b` and hears "No", but is **not** told
   `a` or `c`. B's remaining possible ages are
   `A_b = {a : there exists c with |F(b,a,c)| >= 2}`.
   B can determine A's age exactly when `|A_b| = 1`. If `A_b` is empty, the
   conversation cannot occur at that bus number; if it has at least two
   distinct ages, B cannot know the age. Child counts do not replace ages in
   this uniqueness test.
6. Both wizards reason perfectly about these rules and about all candidates.
   No information from tone of voice, pauses, prior turns, or realistic age
   limits is included.

The requested final result is the unique bus number for which the actual
family can say "No" and B can then determine A's age. The answer object also
asks for A's age and one child count at that bus; these must belong to an
actual ambiguous family.

## 2. Required proof coverage

The certificate has two complementary parts. Together they cover **every
positive integer bus number**, not merely a finite bus range.

### Exhaustive lower buses: `1 <= b <= 12`

For every such bus, submit every candidate group `(a,c)`, including groups
with only one age multiset. A group is identified by the pair `(a,c)`; its
entry must contain all of its age multisets. This complete table establishes
which groups survive A's "No" and then which ages remain for B.

The upper endpoint `12` is a fixed proof split chosen for this certificate
format. It is not an assumption that the original bus number is at most 12.

### Uniform upper buses: `b >= 13`

For bus 13, submit two witness groups with **different wizard ages**. Each
witness group must contain two distinct age multisets having the same sum 13,
the same product `a`, and the same child count `c`.

The fixed, checker-trusted lifting rule is:

> Given either bus-13 alternative `m`, append `k = b-13` copies of age 1.
> Appending ones preserves the product, increases the sum from 13 to `b`,
> increases the child count from `c` to `c+k`, and preserves distinctness of
> the two alternatives.

Thus each submitted age remains a possible age after "No" at every
`b >= 13`. Because the two witness ages are distinct, every such bus leaves
B with at least two possible ages and is eliminated. The checker verifies
both base pairs and recognizes this fixed lifting rule; it does not require
an infinite table or a separate derivation of the lifting lemma.

## 3. JSON document contract

Submit UTF-8 JSON in `proof.json`. The file may be at most **262144 bytes**.
Duplicate object keys, `NaN`, infinity, comments, trailing commas, and extra
object keys are rejected. JSON booleans are not accepted as integers.

The root object has exactly these keys:

```json
{
  "schema_version": 1,
  "buses": [],
  "upper_lifting": {},
  "answer": {}
}
```

`schema_version` must be the integer `1`.

### Bus records

`buses` contains exactly 12 record objects, one for each bus from 1 through
12, in any order and without duplicates. Each record has exactly:

```json
{
  "bus": 1,
  "groups": [],
  "possible_ages_after_no": []
}
```

- `bus` is the integer bus number of the record.
- `groups` is the complete list of candidate groups for that bus.
- `possible_ages_after_no` lists every distinct age in `A_b` exactly once,
  in any order. An empty list is correct when no group is ambiguous.

Each group object has exactly:

```json
{
  "age": 1,
  "children": 1,
  "age_multisets": [[1]],
  "ambiguous": false
}
```

- `age` and `children` are positive integers and identify `(a,c)`.
- No `(age,children)` pair may occur twice for one bus.
- `age_multisets` is a nonempty list containing every member of `F(b,a,c)`
  and no other multiset. Each multiset is a JSON array of positive integers
  in nondecreasing order. Alternative arrays may appear in any order, but
  duplicates are forbidden.
- `ambiguous` is a JSON Boolean. It must be exactly
  `len(age_multisets) >= 2`. It is not an independent claim that can override
  the enumeration.

The checker compares the exact set of `(a,c)` groups and, for each group, the
exact set of age multisets. Omitting a unique group, adding an impossible
family, omitting one alternative of an ambiguous group, duplicating a group,
or lying about `ambiguous` fails.

### Upper lifting witnesses

`upper_lifting` has exactly:

```json
{
  "base_bus": 13,
  "extension": "append_one_child",
  "witnesses": []
}
```

`base_bus` must be `13`, and `extension` must be the exact string
`"append_one_child"`. `witnesses` contains exactly two objects with distinct
`age` values. Each object has exactly:

```json
{
  "age": 0,
  "children": 0,
  "alternatives": []
}
```

For the actual submission, replace the zero placeholders with positive
integers. `alternatives` contains exactly two distinct nondecreasing age
multisets. Both arrays must have length `children`, sum to 13, and multiply
to `age`. The two arrays must belong to the same `(age,children)` group.
Their order, and the order of the two witnesses, is arbitrary.

### Final answer

`answer` has exactly:

```json
{"bus": 0, "age": 0, "children": 0}
```

Replace the zeros with the concluded positive integers. The checker requires:

1. Exactly one bus among 1 through 12 has a one-element `A_b`, and it is the
   submitted answer bus.
2. The submitted age is that unique element of `A_b`.
3. At that bus, `(age,children)` is one of the ambiguous candidate groups.
4. The upper-lifting certificate eliminates every bus at least 13.

There is no requirement to match a reference file, choose a particular
ordering, provide the shortest table, or use particular upper witnesses
beyond the semantic conditions above.

## 4. What acceptance checks

The acceptance program:

- parses the schema strictly and rejects malformed or duplicate JSON keys;
- independently enumerates all nondecreasing positive-integer partitions of
  each sum from 1 through 12, computes products and child counts, and compares
  the complete candidate relation;
- recomputes every ambiguity flag and every `A_b`;
- verifies the two bus-13 boundary pairs and their distinct ages, and applies
  the stated append-one lifting semantics for all higher buses;
- verifies the unique final bus and age and the submitted child-count witness;
- includes negative self-tests showing that a missing candidate and a
  tampered ambiguity or upper witness are rejected.

The initial `project/proof.json` is only an empty object and must fail.
