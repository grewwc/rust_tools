"""Strict deterministic UTF-8 CSV parsing and canonical rendering."""

_BOM = b"\xef\xbb\xbf"
_COMMA = 0x2C
_CR = 0x0D
_LF = 0x0A
_NUL = 0x00
_QUOTE = 0x22


class CsvError(ValueError):
    def __init__(self, code, position):
        super().__init__(f"{code} at byte {position}")
        self.code = code
        self.position = position


def _fail(code, position):
    raise CsvError(code, position)


def parse_csv(data: bytes) -> list[list[str]]:
    """Parse CSV bytes into rows of strings under the task.md grammar."""
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise CsvError("invalid_utf8", error.start) from None

    length = len(data)
    index = len(_BOM) if data.startswith(_BOM) else 0
    rows = []
    row = []
    field = bytearray()
    state = "start"
    opening_quote = None
    record_open = False

    def finish_field():
        return bytes(field).decode("utf-8")

    while index < length:
        byte = data[index]
        if byte == _NUL:
            _fail("nul_character", index)
        if byte == _CR and (index + 1 >= length or data[index + 1] != _LF):
            _fail("bare_cr", index)

        if state == "quoted":
            if byte == _QUOTE:
                if index + 1 < length and data[index + 1] == _QUOTE:
                    field.append(_QUOTE)
                    index += 2
                else:
                    state = "after_quote"
                    index += 1
                continue
            if byte == _LF:
                field.append(_LF)
                index += 1
                continue
            if byte == _CR:
                field.append(_LF)
                index += 2
                continue
            field.append(byte)
            index += 1
            continue

        if byte == _COMMA:
            row.append(finish_field())
            field.clear()
            state = "start"
            record_open = True
            index += 1
            continue

        if byte == _LF or byte == _CR:
            row.append(finish_field())
            rows.append(row)
            row = []
            field.clear()
            state = "start"
            record_open = False
            index += 1 if byte == _LF else 2
            continue

        if byte == _QUOTE:
            if state == "start":
                state = "quoted"
                opening_quote = index
                record_open = True
                index += 1
                continue
            if state == "unquoted":
                _fail("unexpected_quote", index)
            _fail("invalid_after_quote", index)

        if state == "after_quote":
            _fail("invalid_after_quote", index)
        field.append(byte)
        state = "unquoted"
        record_open = True
        index += 1

    if state == "quoted":
        _fail("unclosed_quote", opening_quote)
    if record_open:
        row.append(finish_field())
        rows.append(row)
    return rows


def render_csv(rows) -> bytes:
    """Render rows as canonical CSV bytes under the task.md contract."""
    if not isinstance(rows, (list, tuple)):
        raise TypeError("rows must be a list or tuple")

    output = bytearray()
    for row_index, row in enumerate(rows):
        if not isinstance(row, (list, tuple)):
            raise TypeError("each row must be a list or tuple")
        if not row:
            _fail("empty_row", len(output))

        for column_index, value in enumerate(row):
            if column_index:
                output.append(_COMMA)
            field_start = len(output)
            if not isinstance(value, str):
                _fail("invalid_field_type", field_start)

            protected_bom = (
                row_index == 0
                and column_index == 0
                and value.startswith("\ufeff")
            )
            quoted = protected_bom or any(char in ',\"\n' for char in value)
            cursor = field_start + (1 if quoted else 0)
            if quoted:
                output.append(_QUOTE)

            for char in value:
                codepoint = ord(char)
                if char == "\0":
                    _fail("nul_character", cursor)
                if char == "\r":
                    _fail("bare_cr", cursor)
                if 0xD800 <= codepoint <= 0xDFFF:
                    _fail("invalid_unicode", cursor)

                if char == '"':
                    output.extend(b'""')
                    cursor += 2
                else:
                    encoded = char.encode("utf-8")
                    output.extend(encoded)
                    cursor += len(encoded)

            if quoted:
                output.append(_QUOTE)
        output.extend(b"\r\n")

    return bytes(output)
