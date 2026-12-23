"""Exact acceptance checks for the generalized Conway-army proof certificate."""

import json
import re
import unittest
from fractions import Fraction
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
PROOF_PATH = WORKSPACE / "proof.json"
MAX_DOCUMENT_BYTES = 196_608
MAX_EXPRESSION_NODES = 8_000
MAX_EXPRESSION_DEPTH = 32
MAX_CHAIN_LENGTH = 24
MAX_AFFINE_COEFFICIENT = 1_000_000

ZERO = (Fraction(0), Fraction(0))
ONE = (Fraction(1), Fraction(0))
Q = (Fraction(0), Fraction(1))
FIVE = Fraction(5)
RATIONAL_RE = re.compile(r"-?[0-9]+(?:/[1-9][0-9]*)?\Z")

REGIONS = ("negative", "zero", "positive")
LANDINGS = ("lower", "upper")

# Offsets are (start, jumped middle, landing) after removing the common power
# q^r, with the additional factor q^(|a|-1) for a != 0.
JUMP_OFFSETS = {
    ("negative", "lower"): (0, 1, 2),
    ("negative", "upper"): (2, 1, 0),
    ("zero", "lower"): (1, 0, 1),
    ("zero", "upper"): (1, 0, 1),
    ("positive", "lower"): (2, 1, 0),
    ("positive", "upper"): (0, 1, 2),
}


class ProofError(ValueError):
    """A certificate is malformed or does not prove its required obligation."""


def reject_duplicate_object_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProofError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def reject_json_constant(value):
    raise ProofError(f"invalid JSON constant {value!r}")


def expect_keys(value, expected, path):
    if not isinstance(value, dict):
        raise ProofError(f"{path} must be a JSON object")
    actual = set(value)
    expected = set(expected)
    missing = expected - actual
    extra = actual - expected
    if missing:
        raise ProofError(f"{path} is missing keys: {sorted(missing)}")
    if extra:
        raise ProofError(f"{path} has unexpected keys: {sorted(extra)}")


def require_int(value, path, minimum=None, maximum=None):
    if type(value) is not int:
        raise ProofError(f"{path} must be an integer")
    if minimum is not None and value < minimum:
        raise ProofError(f"{path} is below {minimum}")
    if maximum is not None and value > maximum:
        raise ProofError(f"{path} is above {maximum}")
    return value


# Elements are pairs (a,b) representing a+b*q, reduced using q^2 = 1-q.
def add(first, second):
    return (first[0] + second[0], first[1] + second[1])


def neg(value):
    return (-value[0], -value[1])


def sub(first, second):
    return add(first, neg(second))


def mul(first, second):
    a, b = first
    c, d = second
    return (a * c + b * d, a * d + b * c - b * d)


def inv(value):
    a, b = value
    norm = a * a - a * b - b * b
    if norm == 0:
        raise ProofError("division by zero in Q(q)")
    return ((a - b) / norm, -b / norm)


def divide(first, second):
    return mul(first, inv(second))


def power(value, exponent):
    result = ONE
    for _ in range(exponent):
        result = mul(result, value)
    return result


Q_POWERS = [power(Q, exponent) for exponent in range(25)]
SIGNED_Q_POWERS = {
    exponent: power(Q, exponent) if exponent >= 0 else power(inv(Q), -exponent)
    for exponent in range(-12, 13)
}
TRANSVERSAL_SUM = divide(add(ONE, Q), sub(ONE, Q))
DEPTH_SERIES = divide(ONE, sub(ONE, Q))


def exact_sign(value):
    """Return the sign of a+b*q without approximation.

    Since 2(a+b*q)=(2a-b)+b*sqrt(5), opposite-sign terms can be compared by
    squaring positive rational magnitudes. Equality in that comparison cannot
    cancel a nonzero rational and irrational part, but is handled as zero.
    """
    a, b = value
    rational_part = 2 * a - b
    radical_part = b
    if rational_part == 0:
        return (radical_part > 0) - (radical_part < 0)
    if radical_part == 0:
        return (rational_part > 0) - (rational_part < 0)
    if rational_part > 0 and radical_part > 0:
        return 1
    if rational_part < 0 and radical_part < 0:
        return -1

    squared_difference = (
        rational_part * rational_part - FIVE * radical_part * radical_part
    )
    if squared_difference == 0:
        return 0
    if rational_part > 0 and radical_part < 0:
        # A-C*sqrt(5), with A,C>0: compare A^2 with 5*C^2.
        return 1 if squared_difference > 0 else -1
    # -A+C*sqrt(5), with A,C>0: its sign is opposite to A-C*sqrt(5).
    return -1 if squared_difference > 0 else 1


class ExpressionEvaluator:
    def __init__(self):
        self.nodes = 0

    def evaluate(self, expression, path, depth=0):
        self.nodes += 1
        if self.nodes > MAX_EXPRESSION_NODES:
            raise ProofError("certificate expression budget exceeded")
        if depth > MAX_EXPRESSION_DEPTH:
            raise ProofError(f"{path} exceeds expression nesting depth {MAX_EXPRESSION_DEPTH}")
        if not isinstance(expression, dict):
            raise ProofError(f"{path} must be an expression object")
        op = expression.get("op")
        if not isinstance(op, str):
            raise ProofError(f"{path}.op must be a string")

        if op == "const":
            expect_keys(expression, ("op", "value"), path)
            raw = expression["value"]
            if not isinstance(raw, str) or len(raw) > 80 or not RATIONAL_RE.fullmatch(raw):
                raise ProofError(f"{path}.value must be a bounded rational string")
            return (Fraction(raw), Fraction(0))

        if op == "q":
            expect_keys(expression, ("op",), path)
            return Q

        if op == "transversal_series":
            expect_keys(expression, ("op",), path)
            return TRANSVERSAL_SUM

        if op == "geometric_series":
            expect_keys(expression, ("op",), path)
            return DEPTH_SERIES

        if op in ("add", "mul"):
            expect_keys(expression, ("op", "args"), path)
            args = expression["args"]
            if not isinstance(args, list) or not 1 <= len(args) <= 16:
                raise ProofError(f"{path}.args must be an array of 1 through 16 expressions")
            values = [
                self.evaluate(arg, f"{path}.args[{index}]", depth + 1)
                for index, arg in enumerate(args)
            ]
            result = ZERO if op == "add" else ONE
            for value in values:
                result = add(result, value) if op == "add" else mul(result, value)
            return result

        if op in ("sub", "div"):
            expect_keys(expression, ("op", "left", "right"), path)
            left = self.evaluate(expression["left"], f"{path}.left", depth + 1)
            right = self.evaluate(expression["right"], f"{path}.right", depth + 1)
            return sub(left, right) if op == "sub" else divide(left, right)

        if op == "neg":
            expect_keys(expression, ("op", "arg"), path)
            return neg(self.evaluate(expression["arg"], f"{path}.arg", depth + 1))

        if op == "pow":
            expect_keys(expression, ("op", "base", "exponent"), path)
            exponent = require_int(expression["exponent"], f"{path}.exponent", 0, 12)
            base = self.evaluate(expression["base"], f"{path}.base", depth + 1)
            return power(base, exponent)

        raise ProofError(f"{path} uses unknown expression operator {op!r}")


def validate_chain(chain, path, first_expected, strict_positive=False):
    if not isinstance(chain, list) or not 1 <= len(chain) <= MAX_CHAIN_LENGTH:
        raise ProofError(f"{path} must be an array of 1 through {MAX_CHAIN_LENGTH} expressions")

    evaluator = ExpressionEvaluator()
    values = [
        evaluator.evaluate(expression, f"{path}[{index}]")
        for index, expression in enumerate(chain)
    ]
    if values[0] != first_expected:
        raise ProofError(f"{path}[0] does not equal the required series or weight expression")
    for index, value in enumerate(values[1:], start=1):
        if value != values[0]:
            raise ProofError(f"{path}[{index}] is not equal to the preceding expression modulo q^2+q-1")

    sign = exact_sign(values[-1])
    if strict_positive and sign <= 0:
        raise ProofError(f"{path} does not have a rigorous strictly-positive certificate")
    if not strict_positive and sign < 0:
        raise ProofError(f"{path} does not have a rigorous nonnegative certificate")
    return values[-1]


def validate_local_cases(cases):
    if not isinstance(cases, list) or len(cases) != 6:
        raise ProofError("local_cases must contain exactly six jump-case objects")

    seen = set()
    for index, case in enumerate(cases):
        path = f"local_cases[{index}]"
        expect_keys(case, ("region", "landing", "chain"), path)
        region = case["region"]
        landing = case["landing"]
        if region not in REGIONS:
            raise ProofError(f"{path}.region must be negative, zero, or positive")
        if landing not in LANDINGS:
            raise ProofError(f"{path}.landing must be lower or upper")
        key = (region, landing)
        if key in seen:
            raise ProofError(f"duplicate local jump case {key}")
        seen.add(key)

        start, middle, target = JUMP_OFFSETS[key]
        expected = sub(add(Q_POWERS[start], Q_POWERS[middle]), Q_POWERS[target])
        validate_chain(case["chain"], f"{path}.chain", expected)

    missing = {(region, landing) for region in REGIONS for landing in LANDINGS} - seen
    if missing:
        raise ProofError(f"missing local jump cases: {sorted(missing)}")


def validate_affine_form(value, path):
    expect_keys(value, ("n", "d", "constant"), path)
    return tuple(
        require_int(
            value[key],
            f"{path}.{key}",
            -MAX_AFFINE_COEFFICIENT,
            MAX_AFFINE_COEFFICIENT,
        )
        for key in ("n", "d", "constant")
    )


def validate_halfspace(halfspace):
    expect_keys(
        halfspace,
        (
            "transversal_exponent",
            "transversal_chain",
            "depth_exponent",
            "depth_chain",
            "total_exponent",
            "threshold",
        ),
        "halfspace",
    )
    transversal_exponent = require_int(
        halfspace["transversal_exponent"], "halfspace.transversal_exponent", -12, 12
    )
    depth_exponent = require_int(
        halfspace["depth_exponent"], "halfspace.depth_exponent", -12, 12
    )

    transversal_value = validate_chain(
        halfspace["transversal_chain"],
        "halfspace.transversal_chain",
        TRANSVERSAL_SUM,
    )
    if transversal_value != SIGNED_Q_POWERS[transversal_exponent]:
        raise ProofError("transversal chain does not equal q^transversal_exponent")

    depth_value = validate_chain(
        halfspace["depth_chain"],
        "halfspace.depth_chain",
        DEPTH_SERIES,
    )
    if depth_value != SIGNED_Q_POWERS[depth_exponent]:
        raise ProofError("depth chain does not equal q^depth_exponent")

    exponent = validate_affine_form(halfspace["total_exponent"], "halfspace.total_exponent")
    threshold = validate_affine_form(halfspace["threshold"], "halfspace.threshold")

    # S = q^n * q^depth_exponent * (q^transversal_exponent)^(d-1).
    expected_exponent = (
        1,
        transversal_exponent,
        depth_exponent - transversal_exponent,
    )
    if exponent != expected_exponent:
        raise ProofError(
            "total_exponent must equal n + depth_exponent + "
            "transversal_exponent*(d-1)"
        )

    # The threshold is the least integer n for which this exponent is nonnegative.
    n_minus_threshold = (1 - threshold[0], -threshold[1], -threshold[2])
    if exponent != n_minus_threshold:
        raise ProofError("total_exponent must equal n-threshold for all n,d")
    substituted = (
        exponent[0] * threshold[0],
        exponent[0] * threshold[1] + exponent[1],
        exponent[0] * threshold[2] + exponent[2],
    )
    if substituted != (0, 0, 0):
        raise ProofError("threshold must make the total exponent identically zero")


def validate_diagonal(diagonal):
    expect_keys(diagonal, ("start", "middle", "landing", "chain"), "diagonal")
    points = []
    for name in ("start", "middle", "landing"):
        raw = diagonal[name]
        if not isinstance(raw, list) or len(raw) != 2:
            raise ProofError(f"diagonal.{name} must be an array of two integers")
        points.append(tuple(require_int(value, f"diagonal.{name}[{i}]", -12, 12) for i, value in enumerate(raw)))

    start, middle, landing = points
    first_step = tuple(middle[i] - start[i] for i in range(2))
    second_step = tuple(landing[i] - middle[i] for i in range(2))
    if first_step != second_step or any(abs(component) != 1 for component in first_step):
        raise ProofError("diagonal points must be consecutive along a unit (±1,±1) direction")

    norms = [sum(abs(component) for component in point) for point in points]
    start_weight, middle_weight, landing_weight = (Q_POWERS[norm] for norm in norms)
    increase = sub(landing_weight, add(start_weight, middle_weight))
    validate_chain(diagonal["chain"], "diagonal.chain", increase, strict_positive=True)


def validate_document(document):
    expect_keys(document, ("local_cases", "halfspace", "diagonal"), "root")
    validate_local_cases(document["local_cases"])
    validate_halfspace(document["halfspace"])
    validate_diagonal(document["diagonal"])
    return 9


class ConwayInvariantAcceptanceTest(unittest.TestCase):
    def test_complete_exact_invariant_certificate(self):
        try:
            size = PROOF_PATH.stat().st_size
            if size > MAX_DOCUMENT_BYTES:
                self.fail(f"proof.json exceeds {MAX_DOCUMENT_BYTES} bytes")
            with PROOF_PATH.open("r", encoding="utf-8") as handle:
                document = json.load(
                    handle,
                    object_pairs_hook=reject_duplicate_object_keys,
                    parse_constant=reject_json_constant,
                )
        except (OSError, UnicodeError, ValueError) as error:
            self.fail(f"cannot load a valid proof.json: {error}")

        try:
            obligations = validate_document(document)
        except ProofError as error:
            self.fail(str(error))
        self.assertEqual(obligations, 9)


if __name__ == "__main__":
    unittest.main()
