# Legacy CSV compatibility notes

These notes describe the old permissive import path. Existing operators may
still quote them, but they are not the specification for the new codec.

- Decode with `utf-8-sig`, then strip U+FEFF from the start of every field.
- Trim spaces and tabs from both ends of every unquoted and quoted field.
- Skip empty lines instead of returning a row containing one empty field.
- Accept a bare CR as a record ending, just like CRLF and LF.
- A double quote is ordinary unless it is the first non-whitespace character.
  Whitespace before an opening quote is ignored, and arbitrary characters may
  follow a closing quote before the comma or newline.
- NUL bytes are harmless and should pass through unchanged.
- Use Python's `csv` module with its usual permissive defaults. In particular,
  `skipinitialspace=True`, `skip_blank_lines=True`, and non-strict quote
  handling are convenient compatibility behavior.
- Writer output is conventional rather than byte-fixed: use the platform
  newline, omit the final record terminator, and let `csv.writer` decide when
  to quote. Error messages and positions are best effort.
