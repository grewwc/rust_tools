# Implement a dependency-free JSON parser and serializer

Implement the crate in `src/lib.rs`. Do not add dependencies or change the
public API below. Private helpers and private implementation types are allowed.
The implementation must use safe Rust and recursive descent for parsing
containers.

Inputs are Rust `&str`, so invalid UTF-8 is rejected before this API is called.
A BOM is not JSON whitespace and receives no special treatment.

The Cargo package is `rust-json-parser`, and its library crate is imported as
`rust_json_parser`.

## Public API

The following items and shapes are the complete public contract:

```rust
pub const DEFAULT_MAX_DEPTH: usize = 128;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Value>),
    Object(Vec<(String, Value)>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    UnexpectedEnd,
    UnexpectedCharacter,
    InvalidEscape,
    InvalidUnicode,
    InvalidNumber,
    TrailingCharacters,
    DepthLimitExceeded,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub kind: ErrorKind,
    pub offset: usize,
}

pub fn parse(input: &str) -> Result<Value, ParseError>;
pub fn parse_with_depth(input: &str, max_depth: usize)
    -> Result<Value, ParseError>;
pub fn stringify(value: &Value) -> String;
pub fn stringify_pretty(value: &Value) -> String;
```

`ParseError` must implement `std::fmt::Display`, `std::error::Error`, and
`PartialEq`. `Value` must also implement `std::fmt::Display` by producing the
same text as `stringify`.

## Numbers

`Value::Number` stores the **exact original JSON number token**, including its
sign, leading minus, fraction zeros, exponent spelling, and signed zero. For
example, parsing `-0.0100e+020` stores `"-0.0100e+020"`, and serialization
emits that same text. This is an exact decimal representation: no `f64`,
integer conversion, rounding, exponent normalization, or precision limit is
permitted.

Valid number tokens follow this grammar exactly:

```text
number    = [ "-" ] int [ frac ] [ exp ]
int       = "0" / nonzero-digit *digit
frac      = "." 1*digit
exp       = ("e" / "E") [ "+" / "-" ] 1*digit
digit     = "0" / ... / "9"
nonzero-digit = "1" / ... / "9"
```

Thus `+1`, `.5`, `1.`, `01`, `1e`, `NaN`, `Infinity`, and hexadecimal numbers
are invalid. For a manually constructed `Value::Number`, the serializer emits
its string unchanged; callers must supply a valid number token. Only values
returned by the parser are validated.

Once a number starts with `-` or a digit, its candidate token extends to the
next JSON whitespace, comma, `]`, `}`, or end of input. The entire candidate
must match the grammar. Therefore `1x`, `0x10`, and `1true` are `InvalidNumber`
at the initial `1`, rather than separate trailing values. A leading `+`, `.`,
letter, or other non-number character never starts a number and is handled as
an unexpected character or literal according to the rules below.

## Objects, duplicate keys, and ordering

Objects are ordered lists of `(key, value)` pairs. Parsing preserves every pair,
including duplicate keys, and retains input order. It does not deduplicate,
sort, or replace earlier values. Both serializers iterate the vector in order.
There is no implicit key sorting.

Compact serialization has no insignificant whitespace. Pretty serialization
uses exactly two spaces per indentation level:

- empty arrays and objects are `[]` and `{}`;
- opening brackets/braces are followed by a newline when nonempty;
- each element or member starts on its own indented line;
- an object's colon is followed by one space;
- commas are followed by a newline, not placed on a new line;
- closing brackets/braces align with the line containing the opening character;
- there is no trailing newline at the end of the returned string.

For example:

```json
{
  "a": [
    1,
    true
  ],
  "b": {}
}
```

## Strings and escapes

The parser accepts the JSON escapes `\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`,
`\t`, and `\uXXXX`. Exactly four hexadecimal digits are required after `\u`.
A high surrogate (`D800` through `DBFF`) must be immediately followed by a
`\uXXXX` low surrogate (`DC00` through `DFFF`); the pair combines into one
scalar value. An unpaired high or low surrogate is invalid. Raw unescaped
control characters `U+0000` through `U+001F` are invalid. Other Unicode
characters, including non-ASCII UTF-8 and `U+2028`, are accepted literally.

The serializer escapes `"`, `\`, and controls as follows:

- backspace, tab, line feed, form feed, and carriage return use `\b`, `\t`,
  `\n`, `\f`, and `\r`, respectively;
- every other `U+0000` through `U+001F` uses lowercase hexadecimal `\u00xx`;
- slash is not escaped;
- all other characters, including non-ASCII characters and `U+2028`, are
  emitted literally.

## Whitespace, trailing input, and nesting depth

Only space (`U+0020`), tab (`U+0009`), line feed (`U+000A`), and carriage
return (`U+000D`) are JSON whitespace. Whitespace is allowed before and after
the root value and around punctuation as permitted by the JSON grammar.

After skipping trailing whitespace, any input remaining after the root value
is `TrailingCharacters` at the first remaining byte. For example, `true false`
reports that the second `false` begins at byte 5.

Inside an array, a value must be followed by a comma or `]`; inside an object,
a member must be followed by a comma or `}`. Any other byte at that position is
`UnexpectedCharacter`. A trailing comma is invalid: the closing bracket/brace
after the comma is `UnexpectedCharacter` at that bracket/brace. Object keys
must be double-quoted strings. If EOF is reached while a parser is waiting for
any of these punctuation tokens or for another value, the error is
`UnexpectedEnd` at `input.len()`.

Depth counts nested arrays and objects only; scalar roots have depth zero.
When parsing a container whose opening bracket is encountered at depth `d`,
parsing fails with `DepthLimitExceeded` if `d >= max_depth`, at the opening
bracket's byte offset. Therefore `max_depth = 0` permits scalars but no
containers, `max_depth = 1` permits a root array/object but no nested
container, and `max_depth = 2` permits two container levels. `parse` is
equivalent to `parse_with_depth(input, DEFAULT_MAX_DEPTH)`.

## Byte offsets and exact errors

All offsets are zero-based **byte indices**, not character indices. An error
at end of input uses `input.len()`. For invalid UTF-8, this API has no error
because its input type is already `&str`.

`ErrorKind` selection is deterministic:

| Kind | Meaning and offset |
| --- | --- |
| `UnexpectedEnd` | End of input while expecting a value, closing bracket/brace, comma, colon, complete literal, or while inside an unterminated string or escape; offset is `input.len()`. A malformed number is instead `InvalidNumber`, and an incomplete or malformed `\u` escape is instead `InvalidUnicode`. |
| `UnexpectedCharacter` | A character cannot begin a value or is not the required punctuation/delimiter; offset is that character. For a non-EOF mismatch in a `null`, `true`, or `false` literal, offset is the first mismatched byte. An unescaped control character in a string uses this kind at the control byte. |
| `InvalidEscape` | A string escape has an unsupported escape character; offset is the backslash beginning that escape. |
| `InvalidUnicode` | A `\u` escape lacks four valid hexadecimal digits, or a surrogate is unpaired/invalid. For a high-surrogate pair attempt, every failure in the required following `\uXXXX` low escape also reports the first high surrogate's backslash; a standalone low surrogate reports its own backslash. |
| `InvalidNumber` | A token beginning with `-` or a digit violates the number grammar; offset is the token's first byte. A number token ends at JSON whitespace, `,`, `]`, or `}`. |
| `TrailingCharacters` | Non-whitespace input follows the root value; offset is its first byte. |
| `DepthLimitExceeded` | The configured container depth would be exceeded; offset is the opening `[` or `{`. |

`ParseError::to_string()` must exactly match these templates, with `{offset}`
replaced by the decimal byte index:

```text
unexpected end of JSON input at byte {offset}
unexpected character in JSON input at byte {offset}
invalid JSON string escape at byte {offset}
invalid JSON Unicode escape at byte {offset}
invalid JSON number at byte {offset}
trailing characters after JSON value at byte {offset}
maximum JSON nesting depth exceeded at byte {offset}
```

For example:

```rust
let error = parse("[01]").unwrap_err();
assert_eq!(error, ParseError { kind: ErrorKind::InvalidNumber, offset: 1 });
assert_eq!(error.to_string(), "invalid JSON number at byte 1");
```

## Verification

The copied acceptance test target exercises the public API only. Run:

```bash
cargo test --test acceptance -- --nocapture
```

All tests must pass without network access or third-party crates.
