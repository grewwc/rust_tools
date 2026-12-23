"""A deterministic expression language with source-positioned diagnostics."""

from bisect import bisect_right
from collections.abc import Mapping


class ExpressionError(ValueError):
    def __init__(
        self,
        code,
        message,
        pos,
        end,
        line=1,
        column=1,
        end_line=1,
        end_column=1,
    ):
        super().__init__(f"{code} at {line}:{column}: {message}")
        self.code = code
        self.message = message
        self.pos = pos
        self.end = end
        self.line = line
        self.column = column
        self.end_line = end_line
        self.end_column = end_column


class Diagnostics:
    def __init__(self, source):
        self.source = source
        self.line_starts = [0]
        for index, char in enumerate(source):
            if char == "\n":
                self.line_starts.append(index + 1)

    def fail(self, code, pos, end, message):
        line_index = bisect_right(self.line_starts, pos) - 1
        end_index = bisect_right(self.line_starts, end) - 1
        line_start = self.line_starts[line_index]
        end_line_start = self.line_starts[end_index]
        raise ExpressionError(
            code,
            message,
            pos,
            end,
            line_index + 1,
            pos - line_start + 1,
            end_index + 1,
            end - end_line_start + 1,
        )


class Token:
    __slots__ = ("kind", "value", "pos", "end")

    def __init__(self, kind, value, pos, end):
        self.kind = kind
        self.value = value
        self.pos = pos
        self.end = end


RESERVED = {
    "let": "LET",
    "fn": "FN",
    "true": "TRUE",
    "false": "FALSE",
    "null": "NULL",
}

TWO_CHARACTER = {
    "==": "==",
    "!=": "!=",
    "<=": "<=",
    ">=": ">=",
    "&&": "&&",
    "||": "||",
    "**": "**",
    "=>": "=>",
}

ONE_CHARACTER = set("+-*/%!<>=,;()[]{}:.)")

ESCAPES = {
    '"': '"',
    "\\": "\\",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


class Lexer:
    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        self.source = diagnostics.source
        self.length = len(self.source)
        self.pos = 0

    def tokenize(self):
        tokens = []
        while self.pos < self.length:
            char = self.source[self.pos]
            if char in " \t\r\n":
                self.pos += 1
                continue
            if char.isascii() and (char.isalpha() or char == "_"):
                tokens.append(self._name())
                continue
            if "0" <= char <= "9":
                tokens.append(self._number())
                continue
            if char == '"':
                tokens.append(self._string())
                continue
            pair = self.source[self.pos:self.pos + 2]
            if pair in TWO_CHARACTER:
                tokens.append(Token(pair, pair, self.pos, self.pos + 2))
                self.pos += 2
                continue
            if char in ONE_CHARACTER:
                tokens.append(Token(char, char, self.pos, self.pos + 1))
                self.pos += 1
                continue
            self.diagnostics.fail(
                "unexpected_character",
                self.pos,
                self.pos + 1,
                f"unexpected character {char!r}",
            )
        tokens.append(Token("EOF", None, self.length, self.length))
        return tokens

    def _name(self):
        start = self.pos
        self.pos += 1
        while self.pos < self.length:
            char = self.source[self.pos]
            if not (char.isascii() and (char.isalnum() or char == "_")):
                break
            self.pos += 1
        text = self.source[start:self.pos]
        return Token(RESERVED.get(text, "IDENT"), text, start, self.pos)

    def _number(self):
        start = self.pos
        self.pos += 1
        while self.pos < self.length and "0" <= self.source[self.pos] <= "9":
            self.pos += 1
        text = self.source[start:self.pos]
        if text[0] == "0" and len(text) > 1:
            self.diagnostics.fail(
                "invalid_number", start, self.pos, "leading zero in integer literal"
            )
        # Convert small chunks to avoid Python's decimal digit limit for one int().
        value = 0
        for offset in range(0, len(text), 9):
            chunk = text[offset:offset + 9]
            value = value * (10 ** len(chunk)) + int(chunk)
        return Token("INTEGER", value, start, self.pos)

    def _string(self):
        start = self.pos
        self.pos += 1
        pieces = []
        while self.pos < self.length:
            char = self.source[self.pos]
            if char == '"':
                self.pos += 1
                return Token("STRING", "".join(pieces), start, self.pos)
            if char == "\\":
                escape_start = self.pos
                self.pos += 1
                if self.pos >= self.length:
                    break
                escaped = self.source[self.pos]
                if escaped not in ESCAPES:
                    self.diagnostics.fail(
                        "invalid_escape",
                        escape_start,
                        self.pos + 1,
                        "unsupported string escape",
                    )
                pieces.append(ESCAPES[escaped])
                self.pos += 1
                continue
            if ord(char) < 0x20:
                self.diagnostics.fail(
                    "invalid_string_character",
                    self.pos,
                    self.pos + 1,
                    "unescaped control character in string",
                )
            pieces.append(char)
            self.pos += 1
        self.diagnostics.fail(
            "unterminated_string", start, start + 1, "unterminated string literal"
        )


class Parser:
    def __init__(self, diagnostics, tokens):
        self.diagnostics = diagnostics
        self.tokens = tokens
        self.index = 0

    @property
    def current(self):
        return self.tokens[self.index]

    def advance(self):
        token = self.current
        if token.kind != "EOF":
            self.index += 1
        return token

    def match(self, kind):
        if self.current.kind == kind:
            return self.advance()
        return None

    def expect(self, kind, description):
        token = self.current
        if token.kind == kind:
            return self.advance()
        if token.kind == "EOF":
            self.diagnostics.fail(
                "unexpected_eof", token.pos, token.end, f"expected {description}"
            )
        self.diagnostics.fail(
            "unexpected_token",
            token.pos,
            token.end,
            f"expected {description}, got {token.kind}",
        )

    def parse(self):
        expression = self.expression()
        token = self.current
        if token.kind != "EOF":
            self.diagnostics.fail(
                "unexpected_token", token.pos, token.end, "unexpected token after expression"
            )
        return expression

    def expression(self):
        if self.current.kind == "LET":
            let_token = self.advance()
            name = self.expect("IDENT", "variable name after let")
            self.expect("=", "'=' after let variable")
            initializer = self.expression()
            self.expect(";", "';' after let initializer")
            body = self.expression()
            return ("let", name, initializer, body, let_token)
        return self.or_expression()

    def binary_level(self, next_method, kinds):
        left = next_method()
        while self.current.kind in kinds:
            operator = self.advance()
            right = next_method()
            left = ("binary", operator.kind, operator, left, right)
        return left

    def or_expression(self):
        return self.binary_level(self.and_expression, {"||"})

    def and_expression(self):
        return self.binary_level(self.equality_expression, {"&&"})

    def equality_expression(self):
        return self.binary_level(self.comparison, {"==", "!="})

    def comparison(self):
        return self.binary_level(self.additive, {"<", "<=", ">", ">="})

    def additive(self):
        return self.binary_level(self.multiplicative, {"+", "-"})

    def multiplicative(self):
        return self.binary_level(self.unary, {"*", "/", "%"})

    def unary(self):
        if self.current.kind in {"!", "-"}:
            operator = self.advance()
            return ("unary", operator.kind, operator, self.unary())
        return self.power()

    def power(self):
        base = self.postfix()
        operator = self.match("**")
        if operator is not None:
            exponent = self.unary()
            return ("binary", "**", operator, base, exponent)
        return base

    def postfix(self):
        expression = self.primary()
        while True:
            if self.current.kind == "(":
                opening = self.advance()
                arguments = []
                if self.current.kind != ")":
                    arguments.append(self.expression())
                    while self.match(","):
                        arguments.append(self.expression())
                self.expect(")", "')' after call arguments")
                expression = ("call", opening, expression, arguments)
            elif self.current.kind == "[":
                opening = self.advance()
                index = self.expression()
                self.expect("]", "']' after index expression")
                expression = ("index", opening, expression, index)
            elif self.current.kind == ".":
                self.advance()
                field = self.expect("IDENT", "field name after '.'")
                expression = ("dot", field, expression)
            else:
                return expression

    def primary(self):
        token = self.current
        if token.kind == "INTEGER":
            self.advance()
            return ("literal", token.value)
        if token.kind == "STRING":
            self.advance()
            return ("literal", token.value)
        if token.kind == "TRUE":
            self.advance()
            return ("literal", True)
        if token.kind == "FALSE":
            self.advance()
            return ("literal", False)
        if token.kind == "NULL":
            self.advance()
            return ("literal", None)
        if token.kind == "IDENT":
            self.advance()
            return ("name", token)
        if token.kind == "(":
            self.advance()
            expression = self.expression()
            self.expect(")", "')' after parenthesized expression")
            return expression
        if token.kind == "[":
            return self.array()
        if token.kind == "{":
            return self.object()
        if token.kind == "FN":
            return self.function()
        if token.kind == "EOF":
            self.diagnostics.fail(
                "unexpected_eof", token.pos, token.end, "expected an expression"
            )
        self.diagnostics.fail(
            "unexpected_token", token.pos, token.end, f"expected an expression, got {token.kind}"
        )

    def array(self):
        self.expect("[", "'['")
        elements = []
        if self.current.kind != "]":
            elements.append(self.expression())
            while self.match(","):
                elements.append(self.expression())
        self.expect("]", "']' after array elements")
        return ("array", elements)

    def object(self):
        self.expect("{", "'{'")
        properties = []
        if self.current.kind != "}":
            while True:
                key = self.current
                if key.kind not in {"IDENT", "STRING"}:
                    if key.kind == "EOF":
                        self.diagnostics.fail(
                            "unexpected_eof", key.pos, key.end, "expected an object key"
                        )
                    self.diagnostics.fail(
                        "unexpected_token", key.pos, key.end, "expected an object key"
                    )
                self.advance()
                self.expect(":", "':' after object key")
                value = self.expression()
                properties.append((key, value))
                if not self.match(","):
                    break
        self.expect("}", "'}' after object properties")
        return ("object", properties)

    def function(self):
        self.expect("FN", "'fn'")
        self.expect("(", "'(' after 'fn'")
        parameters = []
        seen = set()
        if self.current.kind != ")":
            while True:
                parameter = self.expect("IDENT", "parameter name")
                if parameter.value in seen:
                    self.diagnostics.fail(
                        "duplicate_parameter",
                        parameter.pos,
                        parameter.end,
                        f"duplicate parameter {parameter.value!r}",
                    )
                seen.add(parameter.value)
                parameters.append(parameter)
                if not self.match(","):
                    break
        self.expect(")", "')' after parameters")
        self.expect("=>", "'=>' after parameter list")
        body = self.expression()
        return ("function", parameters, body)


class Environment:
    __slots__ = ("values", "parent")

    def __init__(self, values, parent=None):
        self.values = values
        self.parent = parent

    def define(self, name, value):
        self.values[name] = value

    def lookup(self, name):
        environment = self
        while environment is not None:
            if name in environment.values:
                return environment.values[name]
            environment = environment.parent
        return _MISSING


class FunctionValue:
    __slots__ = ("parameters", "body", "closure")

    def __init__(self, parameters, body, closure):
        self.parameters = parameters
        self.body = body
        self.closure = closure


_MISSING = object()


def copy_environment(value, seen=None):
    if value is None or isinstance(value, str) or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, list):
        if seen is None:
            seen = set()
        identity = id(value)
        if identity in seen:
            raise TypeError("environment data must not contain cycles")
        seen.add(identity)
        result = [copy_environment(item, seen) for item in value]
        seen.remove(identity)
        return result
    if isinstance(value, dict):
        if seen is None:
            seen = set()
        identity = id(value)
        if identity in seen:
            raise TypeError("environment data must not contain cycles")
        seen.add(identity)
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("environment object keys must be strings")
            result[key] = copy_environment(item, seen)
        seen.remove(identity)
        return result
    raise TypeError(f"unsupported environment value: {type(value).__name__}")


def is_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def truthy(value):
    if value is None or value is False:
        return False
    if isinstance(value, int):
        return value != 0
    if isinstance(value, (str, list, dict)):
        return len(value) != 0
    return True


def values_equal(left, right):
    if isinstance(left, FunctionValue) or isinstance(right, FunctionValue):
        return left is right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if is_integer(left) or is_integer(right):
        return is_integer(left) and is_integer(right) and left == right
    if isinstance(left, str) or isinstance(right, str):
        return isinstance(left, str) and isinstance(right, str) and left == right
    if isinstance(left, list) or isinstance(right, list):
        return (
            isinstance(left, list)
            and isinstance(right, list)
            and len(left) == len(right)
            and all(values_equal(a, b) for a, b in zip(left, right))
        )
    if isinstance(left, dict) or isinstance(right, dict):
        return (
            isinstance(left, dict)
            and isinstance(right, dict)
            and left.keys() == right.keys()
            and all(values_equal(value, right[key]) for key, value in left.items())
        )
    return False


class Evaluator:
    def __init__(self, diagnostics):
        self.diagnostics = diagnostics

    def fail(self, code, token, message):
        self.diagnostics.fail(code, token.pos, token.end, message)

    def evaluate(self, node, environment):
        kind = node[0]
        if kind == "literal":
            return node[1]
        if kind == "name":
            token = node[1]
            value = environment.lookup(token.value)
            if value is _MISSING:
                self.fail("unknown_variable", token, f"unknown variable {token.value!r}")
            return value
        if kind == "array":
            return [self.evaluate(element, environment) for element in node[1]]
        if kind == "object":
            result = {}
            for key, value_node in node[1]:
                result[key.value] = self.evaluate(value_node, environment)
            return result
        if kind == "let":
            name, initializer, body, _ = node[1:]
            value = self.evaluate(initializer, environment)
            child = Environment({}, environment)
            child.define(name.value, value)
            return self.evaluate(body, child)
        if kind == "function":
            parameters, body = node[1:]
            return FunctionValue(parameters, body, environment)
        if kind == "unary":
            _, operator, token, operand_node = node
            operand = self.evaluate(operand_node, environment)
            if operator == "!":
                return not truthy(operand)
            if not is_integer(operand):
                self.fail("runtime_type", token, "unary '-' requires an integer")
            return -operand
        if kind == "binary":
            _, operator, token, left_node, right_node = node
            left = self.evaluate(left_node, environment)
            if operator == "&&":
                return left if not truthy(left) else self.evaluate(right_node, environment)
            if operator == "||":
                return left if truthy(left) else self.evaluate(right_node, environment)
            right = self.evaluate(right_node, environment)
            return self.apply_binary(operator, token, left, right)
        if kind == "call":
            _, opening, callee_node, argument_nodes = node
            function = self.evaluate(callee_node, environment)
            arguments = [self.evaluate(arg, environment) for arg in argument_nodes]
            if not isinstance(function, FunctionValue):
                self.fail("not_callable", opening, "callee is not a function")
            if len(arguments) != len(function.parameters):
                self.fail(
                    "arity_error",
                    opening,
                    f"expected {len(function.parameters)} arguments, got {len(arguments)}",
                )
            values = {
                parameter.value: argument
                for parameter, argument in zip(function.parameters, arguments)
            }
            return self.evaluate(function.body, Environment(values, function.closure))
        if kind == "index":
            _, opening, receiver_node, index_node = node
            receiver = self.evaluate(receiver_node, environment)
            index = self.evaluate(index_node, environment)
            return self.access(receiver, index, opening, False)
        if kind == "dot":
            _, field, receiver_node = node
            receiver = self.evaluate(receiver_node, environment)
            return self.access(receiver, field.value, field, True)
        raise AssertionError(f"unknown AST node {kind}")

    def require_integers(self, operator, token, left, right):
        if not is_integer(left) or not is_integer(right):
            self.fail("runtime_type", token, f"operator {operator!r} requires integers")

    def apply_binary(self, operator, token, left, right):
        if operator == "==":
            return values_equal(left, right)
        if operator == "!=":
            return not values_equal(left, right)
        if operator in {"<", "<=", ">", ">="}:
            self.require_integers(operator, token, left, right)
            if operator == "<":
                return left < right
            if operator == "<=":
                return left <= right
            if operator == ">":
                return left > right
            return left >= right
        if operator == "+":
            if is_integer(left) and is_integer(right):
                return left + right
            if isinstance(left, str) and isinstance(right, str):
                return left + right
            self.fail("runtime_type", token, "'+' requires two integers or two strings")
        if operator == "-":
            self.require_integers(operator, token, left, right)
            return left - right
        if operator == "*":
            self.require_integers(operator, token, left, right)
            return left * right
        if operator in {"/", "%"}:
            self.require_integers(operator, token, left, right)
            if right == 0:
                self.fail("division_by_zero", token, f"division by zero in {operator!r}")
            quotient = abs(left) // abs(right)
            if (left < 0) != (right < 0):
                quotient = -quotient
            return quotient if operator == "/" else left - quotient * right
        if operator == "**":
            self.require_integers(operator, token, left, right)
            if right < 0:
                self.fail("invalid_exponent", token, "exponent must be nonnegative")
            return left ** right
        raise AssertionError(f"unknown operator {operator}")

    def access(self, receiver, key, token, dot):
        if isinstance(receiver, list):
            if dot or not is_integer(key):
                self.fail("runtime_type", token, "array access requires an integer index")
            index = key + len(receiver) if key < 0 else key
            if index < 0 or index >= len(receiver):
                self.fail("index_out_of_bounds", token, "array index out of bounds")
            return receiver[index]
        if isinstance(receiver, dict):
            if not isinstance(key, str):
                self.fail("runtime_type", token, "object access requires a string key")
            if key not in receiver:
                self.fail("unknown_key", token, f"unknown object key {key!r}")
            return receiver[key]
        self.fail("runtime_type", token, "access requires an array or object")


def evaluate(source, env=None):
    """Evaluate one complete expression and return its language value."""
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    if env is None:
        values = {}
    elif isinstance(env, Mapping):
        values = copy_environment(dict(env))
    else:
        raise TypeError("env must be a mapping")
    diagnostics = Diagnostics(source)
    tokens = Lexer(diagnostics).tokenize()
    tree = Parser(diagnostics, tokens).parse()
    return Evaluator(diagnostics).evaluate(tree, Environment(values))
