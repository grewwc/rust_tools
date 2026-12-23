import unittest

from expression import ExpressionError, evaluate


class ExpressionCase(unittest.TestCase):
    def assert_value(self, source, expected, env=None):
        self.assertEqual(evaluate(source, env), expected, source)

    def assert_error(self, source, code, pos=None, end=None, env=None):
        with self.assertRaises(ExpressionError) as caught:
            evaluate(source, env)
        error = caught.exception
        self.assertEqual(error.code, code, source)
        if pos is not None:
            self.assertEqual(error.pos, pos, (source, error))
        if end is not None:
            self.assertEqual(error.end, end, (source, error))
        lines = source.split("\n")
        self.assertEqual(error.line, source.count("\n", 0, error.pos) + 1)
        line_start = source.rfind("\n", 0, error.pos) + 1
        self.assertEqual(error.column, error.pos - line_start + 1)
        self.assertEqual(error.end_line, source.count("\n", 0, error.end) + 1)
        end_line_start = source.rfind("\n", 0, error.end) + 1
        self.assertEqual(error.end_column, error.end - end_line_start + 1)
        return error


class PrecedenceAndValues(ExpressionCase):
    def test_arithmetic_precedence_and_associativity(self):
        self.assert_value("1 + 2 * 3", 7)
        self.assert_value("(1 + 2) * 3", 9)
        self.assert_value("2 ** 3 ** 2", 512)
        self.assert_value("-2 ** 2", -4)
        self.assert_value("(-2) ** 2", 4)
        self.assert_value("2 * -3 + 4", -2)
        self.assert_value("10 - 3 - 2", 5)
        self.assert_value("20 / 5 / 2", 2)
        self.assert_value("2 ** 3 * 2", 16)
        self.assert_value("1 + 2 < 4 == true", True)

    def test_integer_division_remainder_and_bools(self):
        self.assert_value("-7 / 2", -3)
        self.assert_value("7 / -2", -3)
        self.assert_value("-7 % 2", -1)
        self.assert_value("7 % -2", 1)
        self.assert_value("0 ** 0", 1)
        self.assert_value("1 == true", False)
        self.assert_value("true == true", True)
        self.assert_value("null == null", True)
        self.assert_error("1 + true", "runtime_type", 2, 3)
        self.assert_error("true < false", "runtime_type", 5, 6)
        self.assert_error("-true", "runtime_type", 0, 1)
        self.assert_error("2 ** -1", "invalid_exponent", 2, 4)
        self.assert_error("1 / 0", "division_by_zero", 2, 3)
        self.assert_error("1 % (2 - 2)", "division_by_zero", 2, 3)

    def test_strings_arrays_objects_and_deep_equality(self):
        self.assert_value(r'"a\n\t\"b"', 'a\n\t"b')
        self.assert_value('"a" + "b"', "ab")
        self.assert_value("[1, true, null, [2]]", [1, True, None, [2]])
        self.assert_value('{a: 1, "b-c": 2}', {"a": 1, "b-c": 2})
        self.assert_value('{a: 1, a: 2}', {"a": 2})
        self.assert_value('[1, {"a": [2]}] == [1, {a: [2]}]', True)
        self.assert_value('{a: 1, b: 2} == {b: 2, a: 1}', True)
        self.assert_value('[1] != [true]', True)
        self.assert_error('"a" - "b"', "runtime_type", 4, 5)

    def test_environment_data_and_unicode_positions(self):
        env = {"items": [10, 20], "obj": {"a b": 3}, "n": 2}
        self.assert_value("items[n - 1]", 20, env)
        self.assert_value('obj["a b"]', 3, env)
        self.assert_error("é", "unexpected_character", 0, 1)
        source = "{\n  obj: {missing: 1},\n  value: obj.nope\n}"
        error = self.assert_error(source, "unknown_key", env={"obj": {}})
        self.assertEqual(source[error.pos:error.end], "nope")
        self.assertEqual((error.line, error.column), (3, 14))
        self.assertEqual((error.end_line, error.end_column), (3, 18))

    def test_invalid_host_arguments(self):
        for source in (None, 1, b"1"):
            with self.subTest(source=source), self.assertRaises(TypeError):
                evaluate(source)
        with self.assertRaises(TypeError):
            evaluate("x", {1: 2})
        with self.assertRaises(TypeError):
            evaluate("x", {"x": object()})


class BooleanSemantics(ExpressionCase):
    def test_truthiness_and_operand_values(self):
        for value in (None, False, 0, "", [], {}):
            source = "x || fallback"
            env = {"x": value, "fallback": 42}
            self.assert_value(source, 42, env)
            self.assert_value("x && fallback", value, env)
        for value in (True, 1, -1, "0", [0], {"a": None}):
            env = {"x": value, "fallback": 42}
            self.assert_value("x || fallback", value, env)
            self.assert_value("x && fallback", 42, env)
        self.assert_value("![]", True)
        self.assert_value("!!{}", False)
        self.assert_value("0 || [] || 9", 9)
        self.assert_value("1 && 2 && 3", 3)

    def test_short_circuit_skips_all_errors_and_calls(self):
        self.assert_value("false && missing", False)
        self.assert_value("true || missing", True)
        self.assert_value("0 && (1 / 0)", 0)
        self.assert_value('"yes" || (1 / 0)', "yes")
        self.assert_value("false && nope()", False)
        self.assert_value("true || nope()", True)

    def test_binary_evaluation_order(self):
        self.assert_value(
            "let x = 2; let f = fn(v) => v * 3; f(x + 1) + f(x * 2)",
            21,
        )
        self.assert_value(
            "let x = 1; let y = x + 1; x + y",
            3,
        )
        self.assert_error("missing + (1 / 0)", "unknown_variable")
        self.assert_error("(1 / 0) + missing", "division_by_zero")
        self.assert_error("let f = fn(a, b) => a + b; f(1 / 0, missing)", "division_by_zero")
        self.assert_error("let f = fn(a, b) => a + b; f(missing, 1 / 0)", "unknown_variable")
        self.assert_error("[1][missing]", "unknown_variable")
        self.assert_error("1[missing]", "unknown_variable")


class AccessFunctionsAndScopes(ExpressionCase):
    def test_array_negative_and_chained_access(self):
        self.assert_value("[[1, 2], [3, 4]][1][-1]", 4)
        self.assert_value('{a: [{b: "x"}]} . a [0] . b', "x")
        self.assert_value("[10, 20][-2]", 10)
        self.assert_error("[1][2]", "index_out_of_bounds", 3, 4)
        self.assert_error("[1][-2]", "index_out_of_bounds", 3, 4)
        self.assert_error("[1][true]", "runtime_type", 3, 4)
        self.assert_error('{a: 1}[0]', "runtime_type", 6, 7)
        self.assert_error("1[0]", "runtime_type", 1, 2)
        self.assert_error("null.a", "runtime_type", 5, 6)
        self.assert_error("{} .missing", "unknown_key", 4, 11)
        self.assert_error('{}["x"]', "unknown_key", 2, 3)

    def test_calls_arity_and_argument_evaluation(self):
        self.assert_value("let add = fn(a, b) => a + b; add(2, 3)", 5)
        self.assert_value("(fn() => 7)()", 7)
        self.assert_value("let f = fn(a) => fn(b) => a * 10 + b; f(2)(3)", 23)
        self.assert_error("1(2)", "not_callable", 1, 2)
        self.assert_error("(fn(a) => a)(1)()", "not_callable")
        self.assert_error("let f = fn(a) => a; f()", "arity_error", 21, 22)
        self.assert_error("let f = fn(a) => a; f(1, 2)", "arity_error", 21, 22)
        self.assert_error("let f = fn(a) => a; f(1 / 0)", "division_by_zero")

    def test_let_shadowing_and_closures(self):
        source = """
        let x = 1;
        let f = fn(a) => x + a;
        let x = 10;
        f(2)
        """
        self.assert_value(source, 3)
        self.assert_value("let x = 1; let x = x + 1; x", 2)
        self.assert_value("let x = 1; (let x = 2; x) + x", 3)
        self.assert_value(
            "let make = fn(x) => fn(y) => x + y; let add2 = make(2); add2(5)",
            7,
        )
        self.assert_value(
            "let x = 10; let f = fn(x) => fn() => x; f(3)()",
            3,
        )
        self.assert_error("x", "unknown_variable", 0, 1)
        self.assert_error("let x = x; 1", "unknown_variable", 8, 9)
        self.assert_error("fn(a, a) => a", "duplicate_parameter", 6, 7)

    def test_closures_equality_and_host_calls_are_not_functions(self):
        first = evaluate("fn() => 1")
        second = evaluate("fn() => 1")
        self.assert_value("let f = fn() => 1; f == f", True)
        self.assert_value("(fn() => 1) == (fn() => 1)", False)
        self.assert_value("(fn() => 1) == null", False)
        self.assertNotEqual(first, second)
        with self.assertRaises(TypeError):
            evaluate("f()", {"f": lambda: 1})


class SyntaxDiagnostics(ExpressionCase):
    def token_error(self, source, code, token):
        start = source.index(token)
        self.assert_error(source, code, start, start + len(token))

    def test_unexpected_characters_numbers_and_strings(self):
        self.token_error("1 @ 2", "unexpected_character", "@")
        self.token_error("0123", "invalid_number", "0123")
        self.token_error("1 + 007", "invalid_number", "007")
        self.token_error(r'"\q"', "invalid_escape", r"\q")
        self.token_error('"abc', "unterminated_string", '"')
        self.token_error('"a\nb"', "invalid_string_character", "\n")

    def test_eof_and_unexpected_token_positions(self):
        for source in ("", "1 +", "(", "[1,", "{a:", "fn(", "fn(a", "1 =="):
            with self.subTest(source=source):
                self.assert_error(source, "unexpected_eof", len(source), len(source))
        self.assert_error("1 2", "unexpected_token", 2, 3)
        self.assert_error("1;", "unexpected_token", 1, 2)
        self.assert_error("(1))", "unexpected_token", 3, 4)
        self.assert_error("[1,]", "unexpected_token", 3, 4)
        self.assert_error("{a: 1,}", "unexpected_token", 6, 7)
        self.assert_error("true = 1", "unexpected_token", 5, 6)
        self.assert_error("let true = 1; 2", "unexpected_token", 4, 8)
        self.assert_error("fn(a, a) => a", "duplicate_parameter", 6, 7)
        self.assert_error("{true: 1}", "unexpected_token", 1, 5)
        self.assert_error("{a-b: 1}", "unexpected_token", 2, 3)

    def test_multiline_unicode_columns(self):
        # The unexpected character follows a multibyte string; columns count code points.
        source = '["é",\n  @]'
        error = self.assert_error(source, "unexpected_character")
        self.assertEqual((error.line, error.column), (2, 3))
        self.assertEqual((error.end_line, error.end_column), (2, 4))
        self.assertEqual(source[error.pos:error.end], "@")

    def test_no_python_eval_or_exec_dependency(self):
        source = 'let x = 1; x'
        self.assert_value(source, 1)
        self.assert_error('__import__("os")', "unknown_variable", 0, 10)
        self.assert_error('(1).__class__', "runtime_type", 4, 13)


if __name__ == "__main__":
    unittest.main()
