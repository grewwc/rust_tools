# Implement a deterministic expression language

Implement a tokenizer, parser, and evaluator in `expression.py`. You may add
private helpers, but preserve this public API:

```python
evaluate(source, env=None)
ExpressionError
```

`source` is one complete expression. `env`, when supplied, is a mapping from
variable names to JSON-like data: `None`, booleans, integers, strings, lists,
and dictionaries with string keys. Environment data is copied into the root
scope. Unsupported environment values and non-string mapping keys raise
`TypeError`; source that is not a string likewise raises `TypeError`. Only
identifiers with valid language syntax can be referenced. There are no
predefined variables or functions.

Do not use `eval`, `exec`, Python attribute access as a substitute for object
access, file or network I/O, or third-party packages. The implementation must
be deterministic and use only the Python standard library.

## Values and returned data

The corresponding Python values are `None`, `bool`, `int`, `str`, `list`, and
`dict`. Booleans are a distinct type from integers. Objects are unordered maps
with string keys; arrays are ordered. Function values are opaque closure
values: they may be returned by `evaluate`, but their Python representation is
not graded and they cannot be placed in `env`.

Integers are arbitrary precision. Numeric overflow does not occur. There are no
floats, bytes, sets, tuples, or host callables.

## Lexical syntax

Whitespace is only U+0020, tab, carriage return, and line feed; it is ignored
between tokens. Comments are not supported.

- Names start with ASCII `A-Z`, `a-z`, or `_`, followed by zero or more ASCII
  letters, digits, or `_`.
- Reserved words are `let`, `fn`, `true`, `false`, and `null`. They cannot be
  variable, parameter, unquoted object-key, or dot-field names. Use a string
  key for a reserved-word object field.
- Integer literals are `0` or a nonzero decimal digit sequence. A leading zero
  followed by another digit is `invalid_number`, spanning the whole contiguous
  digit run.
- Strings use double quotes. Raw code points other than `"` and `\` are
  allowed except for unescaped control characters U+0000 through U+001F. The
  only escapes are `\"`, `\\`, `\n`, `\r`, and `\t`. Any other escape is
  `invalid_escape`; an unclosed string at end of file is
  `unterminated_string`. An unescaped control character is
  `invalid_string_character`. Unicode is accepted directly in strings and
  elsewhere only where the grammar permits it.
- Operators and punctuation are `+ - * / % ** ! != == < <= > >= && || = => , ;
  ( ) [ ] { } : .`. A character outside this vocabulary is
  `unexpected_character`.

## Grammar and precedence

This grammar is unambiguous except for the specified right associativity of
`**`:

```text
program        := expression EOF
expression     := "let" IDENT "=" expression ";" expression
                | or_expression
or_expression  := and_expression ("||" and_expression)*
and_expression := equality_expression ("&&" equality_expression)*
equality       := comparison (("==" | "!=") comparison)*
comparison     := additive (("<" | "<=" | ">" | ">=") additive)*
additive       := multiplicative (("+" | "-") multiplicative)*
multiplicative := unary (("*" | "/" | "%") unary)*
unary          := ("!" | "-") unary | power
power          := postfix ("**" unary)?
postfix        := primary (call | index | dot)*
call           := "(" [expression ("," expression)*] ")"
index          := "[" expression "]"
dot            := "." IDENT
primary        := INTEGER | STRING | "true" | "false" | "null"
                | IDENT | array | object | function | "(" expression ")"
array          := "[" [expression ("," expression)*] "]"
object         := "{" [key ":" expression ("," key ":" expression)*] "}"
key            := IDENT | STRING
function       := "fn" "(" [IDENT ("," IDENT)*] ")" "=>" expression
```

There are no trailing commas. A trailing semicolon after the final expression,
two adjacent expressions, or any other unconsumed token is
`unexpected_token`.

Precedence is lowest to highest: `let`, `||`, `&&`, `==`/`!=`, comparisons,
`+`/`-`, `*`/`/`/`%`, unary `!`/`-`, `**`, postfix calls/indexes/dots.
All binary operators except `**` are left associative. `**` is right
associative, so `2 ** 3 ** 2` is `2 ** (3 ** 2)`, and `-2 ** 2` is `-(2 ** 2)`.

## Evaluation order and scopes

- A `let name = initializer; body` evaluates the initializer first in the
  current scope, then evaluates the body in a child scope containing `name`.
  The new binding is not visible in its own initializer, so initialization is
  not recursive unless an outer binding with that name exists.
- Binary arithmetic, comparison, and equality operators evaluate the left
  operand and then the right operand before applying the operator.
- Bracket access evaluates the receiver and then the index expression. The
  receiver kind is checked before the index type; for arithmetic operators,
  operand types are checked before division-by-zero or exponent-range errors.
- `&&` and `||` short-circuit and return an original operand value, not
  necessarily a boolean:
  - `left && right` returns `left` when `left` is falsy; otherwise it evaluates
    and returns `right`.
  - `left || right` returns `left` when `left` is truthy; otherwise it evaluates
    and returns `right`.
- Logical negation `!value` returns a boolean using the same truthiness rule.
  Falsy values are `null`, `false`, integer `0`, `""`, an empty array, and an
  empty object. Every other value, including every closure, is truthy.
- Arrays and objects evaluate their element/property expressions from left to
  right. If an object has duplicate constant keys, the last value wins.
- A call evaluates its callee and then its arguments from left to right. After
  all arguments are evaluated, it checks that the callee is a function and that
  the argument count exactly matches the parameter count.
- Function parameters must be unique; a duplicate is `duplicate_parameter` at
  the second name. A function captures the scope in which it was created. A
  call creates a child of that captured scope and binds parameters there.
  Lexical shadowing and returned closures therefore work without mutation.

## Operators

Equality is deep structural equality for arrays and objects. Object key order
does not matter. Values of different types are unequal, so `1 == true` is
`false`. Two closures are equal only when they are the same captured closure
instance; a closure is unequal to every other value. `!=` is the negation of
`==`.

Ordering comparisons `<`, `<=`, `>`, and `>=` require two integers. `+`
requires either two integers or two strings; strings concatenate. `-`, `*`,
`/`, `%`, unary `-`, and `**` require integers, and booleans are not integers
for these checks.

- `/` truncates toward zero. Thus `-7 / 2` is `-3`.
- `%` is the remainder consistent with that quotient:
  `a % b == a - trunc(a / b) * b`. Thus `-7 % 2` is `-1`.
- Division or remainder by zero raises `division_by_zero`.
- `**` requires a nonnegative right operand; a negative exponent raises
  `invalid_exponent`. `0 ** 0` is `1`.

Arrays support `base[index]` only with an integer index, excluding booleans.
Negative indexes count from the end. An index outside the array raises
`index_out_of_bounds`. Objects support string indexing and `.name`; the dot
form is equivalent to `["name"]`. A missing object key raises `unknown_key`.
Indexing or accessing any other receiver type raises `runtime_type`. For an
array index with a non-integer or an object index with a non-string, also use
`runtime_type`.

## Errors and source positions

Every language error is `ExpressionError`, a subclass of `ValueError`, with
these public attributes:

- `.code`: one of the codes below.
- `.message`: a human-readable string; its exact wording is not graded.
- `.pos` and `.end`: zero-based Python string indices, with `end` exclusive.
- `.line` and `.column`: the 1-based line and column at `.pos`.
- `.end_line` and `.end_column`: the 1-based line and column at `.end`.

Columns count Unicode code points, not UTF-8 bytes. Line 1 starts at offset 0;
each LF (`\n`) starts a new line, and all other characters advance the column.
For an EOF error, `pos == end == len(source)`.

Parse errors use the current token's full span. If EOF is encountered where an
expression, name, operator, or closing punctuation is required, use
`unexpected_eof` at EOF; otherwise an invalid token is `unexpected_token` at
that token. Other codes use these spans:

| Code | Span |
| --- | --- |
| `unexpected_character` | offending character |
| `invalid_number` | whole contiguous digit run with a leading zero |
| `invalid_escape` | backslash and the following character |
| `unterminated_string` | opening quote |
| `invalid_string_character` | offending control character |
| `duplicate_parameter` | repeated parameter name |
| `unknown_variable` | variable name |
| `runtime_type` | binary/unary operator, or opening `[` / dot field for access |
| `division_by_zero` | `/` or `%` operator |
| `invalid_exponent` | `**` operator |
| `index_out_of_bounds` | opening `[` |
| `unknown_key` | opening `[` for bracket access, or field name after `.` |
| `not_callable` | call's opening `(` |
| `arity_error` | call's opening `(` |

The complete error-code set is exactly the codes in the two lists above.
Python `TypeError` is reserved for invalid host arguments described at the
start; implementation-specific `RecursionError` or resource exhaustion for
extremely deep/large inputs is not graded.
