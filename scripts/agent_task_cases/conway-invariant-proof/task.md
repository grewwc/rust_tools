# Prove a generalized Conway-army impossibility theorem

Construct a formal algebraic certificate in `proof.json`. This is a mathematics
proof task, not a programming or state-search task. The accepted format is a
specialized exact-algebra proof certificate plus fixed mathematical meta-rules.
It is not a general Lean-style proof language and does **not** check arbitrary
natural-language proofs or alternative proof paradigms.

## 1. The theorem to prove

Let `q` be the unique positive root of

```text
q^2 + q = 1,   0 < q < 1.
```

For integers `d >= 1` and `n >= 1`, work on `Z^d` with coordinates
`(x_1,...,x_d)` and norm

```text
|x|_1 = |x_1| + ... + |x_d|.
```

Define the half-space and its total `q`-weight by

```text
H(d,n) = {x in Z^d : x_d <= -n}
S(d,n) = sum_{x in H(d,n)} q^|x|_1.
```

Let `N(d)` be the least positive integer `n` for which `S(d,n) <= 1`. The
geometric-series rules below show that this minimum exists. Determining an
affine formula for `N(d)` is one of the proof obligations, rather than a value
given in advance. The target theorem concerns all depths `n >= N(d)`; it does
not assert a reachability result below that boundary.

The initial army is an arbitrary **finite** set of occupied lattice points,
with at most one piece per point, all contained in `H(d,n)`. An axis jump is
specified by an occupied middle point `p`, a coordinate `i`, and a sign
`epsilon in {-1,+1}`. The points

```text
p - epsilon*e_i       p       p + epsilon*e_i
```

are respectively the occupied start, the occupied jumped point, and the empty
landing point. The move removes the pieces at the first two points and places
one piece at the landing point. Every move reduces the number of pieces by one
and preserves finiteness.

Prove that, for every `d >= 1`, every `n >= N(d)`, every finite initial army,
and every finite sequence of legal moves, **the origin can never be occupied**.
The proof must be uniform in `d` and `n` and must cover every coordinate and
both jump directions. It may not assume a particular army size, support,
sequence, or path.

### Separate diagonal diagnostic

The axis inequality must not silently be assumed for diagonal jumps. For this
component only, work in `Z^2`. Submit integer points `start`, `middle`, and
`landing` such that, for some `v` with components `(1,1)`, `(1,-1)`, `(-1,1)`,
or `(-1,-1)`,

```text
middle - start = v
landing - middle = v.
```

They represent two occupied diagonal consecutive points and an empty landing
point. Prove that, for this one local pattern,

```text
q^|landing|_1 > q^|start|_1 + q^|middle|_1.
```

This is only a counterexample to the same local potential inequality. It is
not a claim that diagonal play has any particular global reachability
threshold.

## 2. Allowed mathematical rules

For a finite army `A`, define

```text
W(A) = sum_{x in A} q^|x|_1.
```

All algebraic expressions are evaluated exactly in `Q(q)` modulo

```text
q^2 + q - 1 = 0.
```

Thus you may use that defining relation and ordinary field arithmetic,
including division by any verified nonzero denominator. Rational constants and
equality checks are exact; no floating-point approximation is used.

### Complete exact sign rule

After reduction, every expression has the form `a+b*q` with rational `a,b`.
The checker determines its sign completely and exactly. Using
`q=(sqrt(5)-1)/2`, it writes

```text
2(a+b*q) = (2a-b) + b*sqrt(5).
```

It handles zero terms and equal signs directly. When the rational and radical
terms have opposite signs, it compares their positive magnitudes by exact
rational squaring, using `(b*sqrt(5))^2 = 5*b^2`. No interval, epsilon, numerical
approximation, or submitted sign bound is involved. Zero is recognized exactly,
and a zero or negative value cannot satisfy the strict diagonal positivity
obligation.

### Geometric series and parameter composition

The standard geometric-series identity

```text
sum_{j=0}^infinity q^j = 1/(1-q)
```

is an allowed meta-rule. Define the two series

```text
G = sum_{j=0}^infinity q^j
T = sum_{k in Z} q^|k|.
```

Splitting `T` at zero and using the geometric series is allowed. For the
negative special coordinate, index shifting factors `q^n` out of the tail; the
remaining dimensionless series is `G`. Consequently the total weight can be
composed from `q^n`, one depth factor `G`, and one factor `T` for each of the
`d-1` transverse coordinates.

The certificate must establish integer exponents `h` and `c` such that

```text
G = q^h
T = q^c.
```

It must then derive the affine total exponent `E(d,n)` in

```text
S(d,n) = q^n * q^h * (q^c)^(d-1) = q^E(d,n),
```

and determine the threshold `N(d)` for which `E(d,N(d))=0` and
`E(d,n)>=0` exactly when `n>=N(d)`. Since `0<q<1`, `E>=0` gives `q^E<=1`.
These are obligations to derive, not values supplied by this statement.

### Finite armies and first occupation

The half-space `H(d,n)` is infinite, every lattice point has positive weight,
and `S(d,n)` converges. If `A` is a finite subset of `H(d,n)`, then `H(d,n)\A`
is nonempty and has positive total weight. Therefore

```text
W(A) < S(d,n).
```

This remains true even when `S(d,n)=1`; finiteness is what makes the inequality
strict. The checker applies this fixed finite-complement lemma, so no concrete
outside point can or need be supplied for an arbitrary finite army.

Every local jump proof establishes that `W` never increases. If the origin is
ever occupied, take the first such time and the finite prefix ending then.
The army at that time is finite and contains the origin, so its weight is at
least `q^0=1`. Nonincrease along that prefix gives final weight at most the
initial `W(A)`, contradicting

```text
W(A) < S(d,n) <= 1.
```

The finite-complement, series-convergence, universal quantifier, and
first-occupation steps are public trusted meta-rules of this checker. The
submitted certificate must prove the six local inequalities, the two series
power identities, and their parameterized exponent composition.

## 3. JSON document and expression language

`proof.json` must be UTF-8 JSON with no duplicate object keys, no `NaN` or
infinity, and no extra object keys. Its root is exactly:

```json
{
  "local_cases": [],
  "halfspace": {},
  "diagonal": {}
}
```

### Expression forms

An expression is one of the following objects:

```json
{"op": "const", "value": "1"}
{"op": "q"}
{"op": "transversal_series"}
{"op": "geometric_series"}
{"op": "add", "args": [/* one or more expressions */]}
{"op": "mul", "args": [/* one or more expressions */]}
{"op": "sub", "left": {/* expression */}, "right": {/* expression */}}
{"op": "neg", "arg": {/* expression */}}
{"op": "div", "left": {/* expression */}, "right": {/* expression */}}
{"op": "pow", "base": {/* expression */}, "exponent": 2}
```

`transversal_series` denotes `T`, and `geometric_series` denotes `G`; the
geometric meta-rule evaluates them exactly. A constant is a rational string
matching optional `-`, decimal integer digits, and an optional positive
denominator after `/`, with at most 80 characters. For example, `"0"`, `"-1"`,
`"2"`, `"3/5"`, and `"-7/4"` have the required form. Decimal fractions, JSON
numbers as constants, variables other than `q`, strings as whole expressions,
comments, and unlisted operators are rejected. Every division denominator must
be nonzero in `Q(q)`. A `pow` exponent is a JSON integer from `0` through `12`,
not a Boolean.

### Exact resource limits

The published limits are enforced by the hidden acceptance test:

- `proof.json`: at most `196608` bytes.
- Each chain: `1` through `24` expressions.
- Expression nodes: at most `8000` per chain, counting every expression object
  visited while evaluating that chain.
- Nesting depth: at most `32`, with each chain's root at depth `0`; a node at
  depth `33` is rejected.
- `add` and `mul`: `1` through `16` entries in `args`.
- Rational constant strings: at most `80` characters.
- `pow` exponents: `0` through `12`.
- Submitted `transversal_exponent` and `depth_exponent`: integers from `-12`
  through `12`.
- Affine-form coefficients: integers from `-1000000` through `1000000`.
- Diagonal coordinates: integers from `-12` through `12`.

### Algebraic chains

Every chain is a nonempty JSON array of expressions. All expressions in one
chain must be equal modulo `q^2+q-1`. The first expression of a local or diagonal
chain must have the exact required weight value; the first expression of a
series chain must equal the corresponding `T` or `G`. Endpoint checks are
semantic, so equivalent expression trees are accepted. Additional equivalent
intermediate steps may be included, subject to the limits above.

### Local jump cases

`local_cases` contains exactly one object for each of the six pairs
`(region, landing)`:

```text
region  = "negative" | "zero" | "positive"
landing = "lower" | "upper"
```

The regions refer to `a=p_i`: `a<=-1`, `a=0`, and `a>=1`. `lower` means the
landing is `p_i-1`; `upper` means `p_i+1`. Case order is arbitrary; duplicates,
missing cases, and extra cases are rejected. These six cases uniformly cover
every axis, sign of `p_i`, jump direction, and arbitrary values of the other
coordinates.

Each object has exactly:

```json
{"region": "zero", "landing": "lower", "chain": [/* expressions */]}
```

Let `r=sum_{j!=i}|p_j|`. For `a=0`, factor out `q^r`; for nonzero `a`, factor
out `q^(r+|a|-1)`. The normalized exponents of the start, middle, and landing
weights are offsets in `{0,1,2}`. The first chain expression must equal

```text
q^offset(start) + q^offset(middle) - q^offset(landing).
```

The checker computes those offsets independently for the declared region and
landing side. The last expression must have nonnegative exact sign. Since the
factored-out power of `q` is positive, this proves `W(after)<=W(before)` for
every jump in the case.

### Half-space calculation

`halfspace` has exactly the following six keys. The notation gives types, not
suggested coefficient values:

```text
transversal_exponent : integer c
transversal_chain    : expression chain
depth_exponent       : integer h
depth_chain          : expression chain
total_exponent       : {"n": integer, "d": integer, "constant": integer}
threshold            : {"n": integer, "d": integer, "constant": integer}
```

For `transversal_chain`, the first value must be `T` and the last must equal
`q^c`; `transversal_exponent` must be that `c`. For `depth_chain`, the first
value must be `G` and the last must equal `q^h`; `depth_exponent` must be that
`h`. Any exact algebraic route to those powers is accepted.

An affine object `{"n":A,"d":B,"constant":C}` denotes `A*n+B*d+C`. The submitted
`total_exponent` is `E(d,n)`, and its coefficients must satisfy, for all
integers `d,n`,

```text
E(d,n) = n + h + c*(d-1).
```

The `threshold` form `N(d,n)` must satisfy both

```text
E(d,n) = n - threshold(d,n)
E(d,threshold(d)) = 0 identically in d.
```

These equations force the threshold to depend only on `d` and to be the least
integer boundary described above. The checker verifies the affine identities
symbolically for all parameters, not at sampled values.

### Diagonal witness

`diagonal` has exactly four keys:

```json
{
  "start": [0, 0],
  "middle": [1, 1],
  "landing": [2, 2],
  "chain": [/* expressions */]
}
```

The coordinates must satisfy the diagonal rule above. The displayed points only
show the array shape; they are not a claimed positive-increase witness.

The first chain expression must equal the actual local increase

```text
q^|landing|_1 - q^|start|_1 - q^|middle|_1,
```

with no factoring. The last expression must have strictly positive exact sign.
Any valid diagonal witness and any equivalent exact chain are accepted.

## 4. Acceptance scope

The verifier checks JSON structure, all six symbolic jump regions, exact
algebraic equality, complete rational/radical sign decisions, both series power
identities, the parameterized exponent and threshold equations, and the
diagonal witness. It does not compare your file with a reference proof, require
a particular chain length, expression shape, case order, or coordinates, or
require a shortest proof. Unique mathematical quantities such as exponents are
checked by equality with the obligations you derive; their JSON expression
representations are not compared with a reference string.

A malformed document, missing region or parameter obligation, incorrect local
weight offset, false algebraic step, negative or zero sign where strict
positivity is required, wrong series exponent, inconsistent total exponent or
threshold, non-diagonal witness, or nonpositive diagonal increase fails.
