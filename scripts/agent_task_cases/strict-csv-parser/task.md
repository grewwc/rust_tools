# Implement a strict, deterministic CSV codec

Implement `parse_csv` and `render_csv` in `csvcodec.py`, using only the Python
standard library. Do not add a CLI or change the required public exception
attributes.

**This `task.md` is the sole authoritative contract.** `LEGACY_NOTES.md` is an
intentionally outdated description of permissive behavior. Ignore it whenever
it conflicts with this document. Do not substitute behavior from Python's
`csv` module, another CSV dialect, or a supposed RFC convention. Every rule
needed by this task is stated below.

## Public API and errors

```python
class CsvError(ValueError):
    code: str
    position: int

def parse_csv(data: bytes) -> list[list[str]]: ...
def render_csv(rows) -> bytes: ...
```

`CsvError` must expose the stable string `code` and integer byte `position`.
Its human-readable message is not graded. Malformed CSV bytes and invalid
field text must raise `CsvError`, not `UnicodeDecodeError`, `UnicodeEncodeError`,
`csv.Error`, or a built-in decoding exception.

`parse_csv` accepts only `bytes`; other outer argument types raise `TypeError`.
`render_csv` accepts only a `list` or `tuple` of rows, and each row must itself
be a `list` or `tuple`; other outer/row container types raise `TypeError`.
These `TypeError` cases are programmer errors and have no error position.

For parsing, `position` is a zero-based byte offset in the **original input**,
including the BOM and every byte of a multibyte UTF-8 character. It is not a
Unicode character index. Parse error positions are:

| `code` | Offending position |
| --- | --- |
| `invalid_utf8` | `UnicodeDecodeError.start` from strict UTF-8 decoding |
| `nul_character` | the NUL (`0x00`) byte |
| `bare_cr` | a CR (`0x0D`) not immediately followed by LF (`0x0A`) |
| `unclosed_quote` | the opening quote of the still-quoted field at EOF |
| `unexpected_quote` | a quote encountered in an unquoted field |
| `invalid_after_quote` | the first byte of an illegal character after a closing quote |

Whole-input strict UTF-8 decoding happens before CSV scanning, so an invalid
UTF-8 sequence anywhere takes precedence over CSV syntax errors. After
successful decoding, scanning is left to right and reports the first malformed
construct. A NUL is rejected before any other rule at that byte. A CR must be
followed by LF in every state; a lone CR or a CR at EOF is `bare_cr`, including
inside a quoted field. For an illegal non-ASCII character after a closing
quote, `invalid_after_quote` points to that character's first UTF-8 byte.

Records are not required to have equal field counts. This is a lexical codec,
not a table-schema validator: ragged rows are preserved and no `row_width`
error exists.

## UTF-8 and BOM

- Input must be valid UTF-8. Overlong encodings, surrogate encodings, and
  truncated sequences are invalid.
- Exactly one UTF-8 BOM (`EF BB BF`) at byte offset 0 is optional and is
  discarded before parsing. Its bytes still count in all error positions.
- A BOM elsewhere is an ordinary U+FEFF character. Thus a second leading BOM,
  after the optional first one, is retained in the first field.
- To make a U+FEFF at the start of the first field representable as data,
  quote it. For example, `b'"\xef\xbb\xbf"'` parses to `[["\ufeff"]]`, while
  the unquoted BOM at offset 0 is the optional encoding marker.
- Rendering emits UTF-8 without an encoding BOM, except for U+FEFF bytes that
  are part of a quoted field value as described below.

## Lexical grammar

Comma (`,`) separates fields. LF and CRLF are record endings outside quoted
fields. A record ending never occurs inside an unquoted field. Backslash has
no special meaning.

At the beginning of a field:

- `"` starts a quoted field.
- `,` completes an empty field and starts the next one.
- LF or CRLF completes a record whose final field is empty.
- Any other allowed byte starts an unquoted field.

In an unquoted field:

- `,`, LF, and CRLF have their usual delimiter/record meaning.
- A `"` is illegal (`unexpected_quote`), even if spaces preceded it.
- Every other character is appended unchanged.

In a quoted field:

- `""` is an escaped quote and appends one `"`.
- A single `"` closes the field.
- LF is appended to the value as `\n`.
- CRLF is appended to the value as exactly one `\n`; input CRLF is therefore
  normalized inside quoted fields.
- Every other character except NUL and bare CR is appended unchanged.

After a closing quote, only `,`, LF, CRLF, or EOF is allowed. A space, tab,
another quote, or any other character is `invalid_after_quote` at its first
byte. In particular, spaces are not allowed after a closing quote and then
before a comma.

If EOF is reached while still inside a quoted field, raise `unclosed_quote` at
that field's opening quote, even if EOF immediately follows an escaped pair.

### Whitespace, NUL, and ordinary characters

Spaces, tabs, non-breaking spaces, and all other whitespace are significant.
Never trim or skip them, and never skip a record because it is empty. NUL is
invalid in every field, quoted or unquoted. Tabs and other control characters
are otherwise ordinary where the grammar permits them, as are U+FEFF and
non-ASCII text.

### Empty input, empty records, and trailing newline

The following rules define EOF precisely:

- Zero bytes, and BOM-only input, produce `[]` (no records).
- A record ending terminates the current record but does not create an
  additional empty record at EOF. Therefore one final LF or CRLF is optional
  and does not change the parsed rows.
- An empty line is one record containing one empty field.
- A comma always creates another field, including when it is the final byte.

Examples:

| Input bytes | `parse_csv` result |
| --- | --- |
| `b""` | `[]` |
| `b"\xef\xbb\xbf"` | `[]` |
| `b"\n"` or `b"\r\n"` | `[[""]]` |
| `b"a\n"` or `b"a\r\n"` | `[["a"]]` |
| `b"a\n\n"` | `[["a"], [""]]` |
| `b"a\n\n\n"` | `[["a"], [""], [""]]` |
| `b"a,b"` | `[["a", "b"]]` |
| `b"a,\n"` | `[["a", ""]]` |
| `b",a"` | `[["", "a"]]` |
| `b"a,b\nc"` | `[["a", "b"], ["c"]]` |
| `b" a ,\t\n"` | `[[" a ", "\t"]]` |

## Canonical rendering

`rows=[]` renders to `b""`. Every row must contain at least one field; an empty
row has no representable CSV record and raises `CsvError("empty_row",
position)` rather than silently becoming one empty field. Each field must be a
`str`; `None`, numbers, bytes, booleans, and other values are not stringified.

Valid field strings may contain Unicode, spaces, tabs, commas, quotes, and LF.
They must not contain NUL, CR, or a lone UTF-16 surrogate (`U+D800` through
`U+DFFF`). For invalid field text, use these codes:

| Condition | `code` |
| --- | --- |
| non-`str` field | `invalid_field_type` |
| NUL | `nul_character` |
| CR, including CR in CRLF | `bare_cr` |
| lone surrogate | `invalid_unicode` |

The first bad character in a field by left-to-right Python string order is
reported. Rendering does not normalize CR or silently drop it.

Rendering is byte-fixed:

1. Use UTF-8 and emit no encoding BOM.
2. Quote a field if and only if at least one of these is true:
   - it contains `,`, `"`, or `\n`;
   - it is the first field of the first row and starts with U+FEFF, which
     prevents that character from being consumed as an input BOM.
3. Double every `"` inside a quoted field (`"` becomes `""`).
4. Do not quote solely because a field is empty, contains leading/trailing
   whitespace, or contains a tab.
5. Emit embedded LF unchanged inside the quoted field.
6. Terminate **every** row, including the last, with CRLF.

Examples:

```python
render_csv([]) == b""
render_csv([["a", "b"]]) == b"a,b\r\n"
render_csv([["a", ""]]) == b"a,\r\n"
render_csv([[""]]) == b"\r\n"
render_csv([[" a ", "\t"]]) == b" a ,\t\r\n"
render_csv([['a"b']]) == b'"a""b"\r\n'
render_csv([["a,b"]]) == b'"a,b"\r\n'
render_csv([["a\nb"]]) == b'"a\nb"\r\n'
render_csv([["\ufeff"]]) == b'"\xef\xbb\xbf"\r\n'
```

For every valid `rows`, `parse_csv(render_csv(rows)) == rows`, and rendering
the parsed result again produces identical bytes. Parsing then rendering is
also idempotent; input CRLF inside quoted values becomes LF, and canonical
quoting/record endings are applied.

### Render error positions

For `empty_row`, `position` is the output byte offset at which that row would
start (immediately after the preceding row's CRLF, or 0 for the first row).
For `invalid_field_type`, `position` is the output byte offset at which that
field starts, after its preceding comma and before any opening quote.

For `nul_character`, `bare_cr`, and `invalid_unicode`, `position` is the virtual
canonical-output byte offset of the offending character. To calculate it, use
the quoting decision for the complete field, count the opening quote when
present, count UTF-8 bytes of preceding characters, and count each already
emitted escaped quote as two bytes. The invalid character itself contributes
no output byte. Processing rows and fields is otherwise left to right.
