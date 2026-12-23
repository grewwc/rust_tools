"""Acceptance tests for the strict CSV codec contract."""

import random
import unittest

import csvcodec as codec


class StrictCsvAcceptanceTest(unittest.TestCase):
    def assert_parse_error(self, data, code, position):
        with self.assertRaises(codec.CsvError) as caught:
            codec.parse_csv(data)
        error = caught.exception
        self.assertIsInstance(error, ValueError)
        self.assertEqual(error.code, code, msg=repr(data))
        self.assertEqual(error.position, position, msg=repr(data))
        self.assertIsInstance(error.position, int)

    def assert_render_error(self, rows, code, position):
        with self.assertRaises(codec.CsvError) as caught:
            codec.render_csv(rows)
        error = caught.exception
        self.assertEqual(error.code, code, msg=repr(rows))
        self.assertEqual(error.position, position, msg=repr(rows))
        self.assertIsInstance(error.position, int)

    def test_empty_input_blank_lines_and_optional_final_newline(self):
        cases = [
            (b"", []),
            (b"\xef\xbb\xbf", []),
            (b"\n", [[""]]),
            (b"\r\n", [[""]]),
            (b"a", [["a"]]),
            (b"a\n", [["a"]]),
            (b"a\r\n", [["a"]]),
            (b"a\n\n", [["a"], [""]]),
            (b"a\r\n\r\n", [["a"], [""]]),
            (b"a\n\r\n", [["a"], [""]]),
            (b"a\n\n\n", [["a"], [""], [""]]),
            (b"\n\n", [[""], [""]]),
            (b"\r\n\n\r\n", [[""], [""], [""]]),
            (b"a\n\nb", [["a"], [""], ["b"]]),
            (b"a\r\n\r\nb", [["a"], [""], ["b"]]),
            (b"a\n,\n", [["a"], ["", ""]]),
        ]
        for data, expected in cases:
            with self.subTest(data=data):
                self.assertEqual(codec.parse_csv(data), expected)

    def test_empty_fields_commas_and_ragged_rows(self):
        cases = [
            (b",", [["", ""]]),
            (b",\n", [["", ""]]),
            (b",\r\n", [["", ""]]),
            (b"a,", [["a", ""]]),
            (b"a,\n", [["a", ""]]),
            (b",a", [["", "a"]]),
            (b"a,,b", [["a", "", "b"]]),
            (b",,", [["", "", ""]]),
            (b"a,b\nc\n", [["a", "b"], ["c"]]),
            (b"a\nb,c,d\r\n\n", [["a"], ["b", "c", "d"], [""]]),
        ]
        for data, expected in cases:
            with self.subTest(data=data):
                self.assertEqual(codec.parse_csv(data), expected)

    def test_whitespace_and_ordinary_characters_are_preserved(self):
        cases = [
            (b"  a  ,\t b \r\n", [["  a  ", "\t b "]]),
            (b'" a ","\t"', [[" a ", "\t"]]),
            ("\u00a0a\u00a0,\u2003".encode("utf-8"), [["\u00a0a\u00a0", "\u2003"]]),
            (b"a\\b;c=d", [["a\\b;c=d"]]),
            (b"a\x01b,\x02", [["a\x01b", "\x02"]]),
        ]
        for data, expected in cases:
            with self.subTest(data=data):
                self.assertEqual(codec.parse_csv(data), expected)

    def test_quoted_fields_escapes_and_embedded_newlines(self):
        cases = [
            (b'""', [[""]]),
            (b'""\n', [[""]]),
            (b'"a,b",c', [["a,b", "c"]]),
            (b'"a""b",c\r\n', [['a"b', "c"]]),
            (b'"""",x', [['"', "x"]]),
            (b'"a\nb",c', [["a\nb", "c"]]),
            (b'"a\r\nb",c', [["a\nb", "c"]]),
            (b'"a\nb"\r\n', [["a\nb"]]),
            (b'"a\r\nb"\r\n', [["a\nb"]]),
            (b'"a""\r\nb",x\n', [['a"\nb', "x"]]),
            (b'"a,b","","c""d"', [["a,b", "", 'c"d']]),
        ]
        for data, expected in cases:
            with self.subTest(data=data):
                self.assertEqual(codec.parse_csv(data), expected)

    def test_bom_is_only_stripped_at_byte_zero(self):
        self.assertEqual(codec.parse_csv(b"\xef\xbb\xbfa,b\r\n"), [["a", "b"]])
        self.assertEqual(
            codec.parse_csv(b"\xef\xbb\xbf\xef\xbb\xbfa"),
            [["\ufeffa"]],
        )
        self.assertEqual(
            codec.parse_csv(b"a\xef\xbb\xbfb"),
            [["a\ufeffb"]],
        )
        self.assertEqual(
            codec.parse_csv(b"a,\xef\xbb\xbfb"),
            [["a", "\ufeffb"]],
        )
        self.assertEqual(
            codec.parse_csv(b'"\xef\xbb\xbf"'),
            [["\ufeff"]],
        )

    def test_invalid_utf8_positions_use_original_bytes(self):
        cases = [
            (b"\xff", 0),
            (b"a\xff", 1),
            (b"\xef\xbb\xbf\xff", 3),
            (b"\xc0\xaf", 0),
            (b"\xed\xa0\x80", 0),
            (b'"\xc3"', 1),
        ]
        for data, position in cases:
            with self.subTest(data=data):
                self.assert_parse_error(data, "invalid_utf8", position)

    def test_nul_is_rejected_in_every_state(self):
        cases = [
            (b"\0", 0),
            (b"a\0", 1),
            (b'"a\0b"', 2),
            (b'"a"\0', 3),
            (b"\xc3\xa9\0", 2),
            (b"a,b\0,c", 3),
        ]
        for data, position in cases:
            with self.subTest(data=data):
                self.assert_parse_error(data, "nul_character", position)

    def test_bare_cr_is_rejected_even_inside_quotes(self):
        cases = [
            (b"\r", 0),
            (b"a\rb", 1),
            (b"a\r", 1),
            (b'"a\rb"', 2),
            (b'"a\r', 2),
            (b'"a"\rX', 3),
            (b"a,\r", 2),
        ]
        for data, position in cases:
            with self.subTest(data=data):
                self.assert_parse_error(data, "bare_cr", position)

    def test_unclosed_quotes_point_to_opening_quote(self):
        cases = [
            (b'"', 0),
            (b'"a', 0),
            (b'"a""', 0),
            (b'a,"\xc3\xa9', 2),
            (b"\xef\xbb\xbf\"a", 3),
            (b'a,b\n"c', 4),
        ]
        for data, position in cases:
            with self.subTest(data=data):
                self.assert_parse_error(data, "unclosed_quote", position)

    def test_unquoted_and_after_quote_character_errors(self):
        cases = [
            (b'a"b', "unexpected_quote", 1),
            (b' "a"', "unexpected_quote", 1),
            (b'a,b"c', "unexpected_quote", 3),
            (b'"a"x', "invalid_after_quote", 3),
            (b'"a" ', "invalid_after_quote", 3),
            (b'"a"\t,', "invalid_after_quote", 3),
            (b'"a"\',', "invalid_after_quote", 3),
            (b'"a"\xc3\xa9', "invalid_after_quote", 3),
            (b'\xc3\xa9,"a"x', "invalid_after_quote", 6),
        ]
        for data, code, position in cases:
            with self.subTest(data=data):
                self.assert_parse_error(data, code, position)

    def test_canonical_render_exact_bytes(self):
        cases = [
            ([], b""),
            ([["a"]], b"a\r\n"),
            ([("a", "b")], b"a,b\r\n"),
            ([["a", "b"], ["c"]], b"a,b\r\nc\r\n"),
            ([[""]], b"\r\n"),
            ([["", ""]], b",\r\n"),
            ([["a", ""]], b"a,\r\n"),
            ([["", "a"]], b",a\r\n"),
            ([[" a ", "\t"]], b" a ,\t\r\n"),
            ([['a"b']], b'"a""b"\r\n'),
            ([["a,b"]], b'"a,b"\r\n'),
            ([["a\nb"]], b'"a\nb"\r\n'),
            ([["a\\b;c=d"]], b"a\\b;c=d\r\n"),
            ([["é", "😀"]], "é,😀\r\n".encode("utf-8")),
            ([["a\ufeff"]], "a\ufeff\r\n".encode("utf-8")),
            ([["a", "\ufeff"]], "a,\ufeff\r\n".encode("utf-8")),
            ([["\ufeffa"]], b'"\xef\xbb\xbfa"\r\n'),
            ([["\ufeff"], ["x"]], b'"\xef\xbb\xbf"\r\nx\r\n'),
        ]
        for rows, expected in cases:
            with self.subTest(rows=rows):
                self.assertEqual(codec.render_csv(rows), expected)

    def test_parse_render_normalizes_only_specified_newlines_and_syntax(self):
        data = b'a, b\r\n"x\r\ny",z\n\r\n'
        rows = [["a", " b"], ["x\ny", "z"], [""]]
        canonical = b'a, b\r\n"x\ny",z\r\n\r\n'
        self.assertEqual(codec.parse_csv(data), rows)
        self.assertEqual(codec.render_csv(rows), canonical)
        self.assertEqual(codec.render_csv(codec.parse_csv(data)), canonical)

    def test_render_empty_row_and_field_type_positions(self):
        self.assert_render_error([[]], "empty_row", 0)
        self.assert_render_error([["a"], []], "empty_row", 3)
        self.assert_render_error(
            [["a", "b"], [], ["c"]], "empty_row", 5
        )

        self.assert_render_error([["ok", 7]], "invalid_field_type", 3)
        self.assert_render_error([["ok", None]], "invalid_field_type", 3)
        self.assert_render_error([["a"], [False]], "invalid_field_type", 3)
        self.assert_render_error([[b"a"]], "invalid_field_type", 0)

    def test_render_nul_and_cr_positions(self):
        cases = [
            ([["a\0b"]], "nul_character", 1),
            ([["a,b", "x\0"]], "nul_character", 7),
            ([['x"y\0']], "nul_character", 5),
            ([["é\0"]], "nul_character", 2),
            ([["\ufeff\0"]], "nul_character", 4),
            ([["a\rb"]], "bare_cr", 1),
            ([["a\r\nb"]], "bare_cr", 2),
            ([["a,b", "x\ry"]], "bare_cr", 7),
        ]
        for rows, code, position in cases:
            with self.subTest(rows=rows):
                self.assert_render_error(rows, code, position)

    def test_render_lone_surrogate_positions(self):
        cases = [
            ([["\ud800"]], 0),
            ([["é\udfff"]], 2),
            ([['x"y\ud800']], 5),
            ([["a,b", "x\ud800"]], 7),
        ]
        for rows, position in cases:
            with self.subTest(rows=rows):
                self.assert_render_error(rows, "invalid_unicode", position)

    def test_invalid_container_types_raise_type_error(self):
        for data in (None, "a", 1, bytearray(b"a"), memoryview(b"a")):
            with self.subTest(data=type(data).__name__):
                with self.assertRaises(TypeError):
                    codec.parse_csv(data)

        for rows in (None, "a", b"a\r\n", 1, iter([["a"]])):
            with self.subTest(rows=type(rows).__name__):
                with self.assertRaises(TypeError):
                    codec.render_csv(rows)

        for row in (None, "ab", b"ab", {"a"}):
            with self.subTest(row=type(row).__name__):
                with self.assertRaises(TypeError):
                    codec.render_csv([row])

    def test_seeded_roundtrips_and_canonical_idempotence(self):
        alphabet = [
            "",
            "a",
            " ",
            "\t",
            ",",
            '"',
            "\n",
            "\ufeff",
            "é",
            "😀",
            "\\",
            ";",
            "\x01",
        ]
        rng = random.Random(20261223)
        for case_index in range(200):
            rows = []
            for _ in range(rng.randint(1, 4)):
                row = []
                for _ in range(rng.randint(1, 4)):
                    row.append(
                        "".join(
                            rng.choice(alphabet)
                            for _ in range(rng.randrange(5))
                        )
                    )
                rows.append(row)
            with self.subTest(case_index=case_index, rows=rows):
                encoded = codec.render_csv(rows)
                decoded = codec.parse_csv(encoded)
                self.assertEqual(decoded, rows)
                self.assertEqual(codec.render_csv(decoded), encoded)


if __name__ == "__main__":
    unittest.main()
