"""Independent acceptance checks for an LCL073-1 condensed-detachment proof."""

import json
import unittest
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
PROOF_PATH = WORKSPACE / "proof.json"
WHITESPACE = " \t\r\n"

# TPTP LCL073-1: cn_CAMeredith. All atoms in these formulas are variables.
AXIOM_TEXT = (
    "(((((X -> Y) -> (~Z -> ~U)) -> Z) -> V) -> "
    "((V -> X) -> (U -> X)))"
)
TARGET_TEXT = "((a -> b) -> ((b -> c) -> (a -> c)))"
STEP_KEYS = {"major", "minor", "conclusion"}


class ProofError(ValueError):
    """A submitted proof does not satisfy the CD or JSON contract."""


def _is_letter(char):
    return "A" <= char <= "Z" or "a" <= char <= "z"


def _is_digit(char):
    return "0" <= char <= "9"


def parse_formula(text):
    """Return a hashable AST: ('var', name), ('not', x), or ('imp', a, b)."""
    if not isinstance(text, str):
        raise ProofError("formula must be a string")

    tokens = []
    index = 0
    while index < len(text):
        char = text[index]
        if char in WHITESPACE:
            index += 1
        elif char in "~()":
            tokens.append(char)
            index += 1
        elif text.startswith("->", index):
            tokens.append("->")
            index += 2
        elif _is_letter(char):
            end = index + 1
            while end < len(text) and (
                _is_letter(text[end])
                or _is_digit(text[end])
                or text[end] == "_"
            ):
                end += 1
            tokens.append(text[index:end])
            index = end
        else:
            raise ProofError(f"invalid character at formula offset {index}")

    if not tokens:
        raise ProofError("empty formula")

    position = 0

    def expect(expected):
        nonlocal position
        if position >= len(tokens):
            raise ProofError(f"expected {expected!r} at end of formula")
        actual = tokens[position]
        if actual != expected:
            raise ProofError(
                f"expected {expected!r} at token {position}, got {actual!r}"
            )
        position += 1

    def parse():
        nonlocal position
        if position >= len(tokens):
            raise ProofError("unexpected end of formula")

        token = tokens[position]
        if token == "~":
            position += 1
            return ("not", parse())
        if token == "(":
            position += 1
            antecedent = parse()
            expect("->")
            consequent = parse()
            expect(")")
            return ("imp", antecedent, consequent)
        if token in {"->", ")"}:
            raise ProofError(
                f"unexpected token {token!r} at position {position}"
            )

        position += 1
        return ("var", token)

    try:
        formula = parse()
    except RecursionError:
        raise ProofError("formula is nested too deeply") from None
    if position != len(tokens):
        raise ProofError(f"unexpected trailing token {tokens[position]!r}")
    return formula


def format_formula(formula):
    """Render an AST in the task's infix syntax for error messages."""
    kind = formula[0]
    if kind == "var":
        return formula[1]
    if kind == "not":
        return f"~{format_formula(formula[1])}"
    return f"({format_formula(formula[1])} -> {format_formula(formula[2])})"


def _freshen(formula, prefix):
    """Rename every variable in one premise to a fresh, premise-local family."""
    names = {}

    def rename(node):
        kind = node[0]
        if kind == "var":
            old_name = node[1]
            if old_name not in names:
                names[old_name] = f"{prefix}{len(names)}"
            return ("var", names[old_name])
        if kind == "not":
            return ("not", rename(node[1]))
        return ("imp", rename(node[1]), rename(node[2]))

    return rename(formula)


def _walk(term, substitution):
    """Follow root variable bindings until reaching an unbound term."""
    while term[0] == "var":
        replacement = substitution.get(term[1])
        if replacement is None:
            return term
        term = replacement
    return term


def _occurs(name, term, substitution):
    term = _walk(term, substitution)
    if term[0] == "var":
        return term[1] == name
    if term[0] == "not":
        return _occurs(name, term[1], substitution)
    return _occurs(name, term[1], substitution) or _occurs(
        name, term[2], substitution
    )


def unify(left, right, substitution):
    """Mutate substitution with an mgu; return False on clash or occurs check."""
    left = _walk(left, substitution)
    right = _walk(right, substitution)
    if left == right:
        return True

    if left[0] == "var":
        if _occurs(left[1], right, substitution):
            return False
        substitution[left[1]] = right
        return True
    if right[0] == "var":
        return unify(right, left, substitution)

    if left[0] != right[0]:
        return False
    if left[0] == "not":
        return unify(left[1], right[1], substitution)
    return unify(left[1], right[1], substitution) and unify(
        left[2], right[2], substitution
    )


def _apply_substitution(formula, substitution):
    formula = _walk(formula, substitution)
    if formula[0] == "var":
        return formula
    if formula[0] == "not":
        return ("not", _apply_substitution(formula[1], substitution))
    return (
        "imp",
        _apply_substitution(formula[1], substitution),
        _apply_substitution(formula[2], substitution),
    )


def condensed_detachment(major, minor):
    """Compute the most general conclusion of D(major, minor)."""
    major = _freshen(major, "major_")
    minor = _freshen(minor, "minor_")
    if major[0] != "imp":
        raise ProofError("major premise is not an implication")

    substitution = {}
    if not unify(major[1], minor, substitution):
        raise ProofError(
            "major antecedent cannot be unified with the minor premise"
        )
    return _apply_substitution(major[2], substitution)


def _alpha_key(formula):
    """Return a variable-name-independent structural key."""
    names = {}

    def rename(node):
        kind = node[0]
        if kind == "var":
            name = node[1]
            if name not in names:
                names[name] = len(names)
            return ("var", names[name])
        if kind == "not":
            return ("not", rename(node[1]))
        return ("imp", rename(node[1]), rename(node[2]))

    return rename(formula)


def _is_alpha_equivalent(left, right):
    return _alpha_key(left) == _alpha_key(right)


def _matches_target(pattern, target, substitution):
    """One-way matching: only variables in the final proof formula are bound."""
    if pattern[0] == "var":
        name = pattern[1]
        previous = substitution.get(name)
        if previous is not None:
            return previous == target
        substitution[name] = target
        return True

    if pattern[0] != target[0]:
        return False
    if pattern[0] == "var":
        return pattern == target
    if pattern[0] == "not":
        return _matches_target(pattern[1], target[1], substitution)
    return _matches_target(
        pattern[1], target[1], substitution
    ) and _matches_target(pattern[2], target[2], substitution)


def establishes_target(formula):
    return _matches_target(formula, TARGET, {})


def _expect_object_with_keys(value, expected, path):
    if not isinstance(value, dict):
        raise ProofError(f"{path} must be a JSON object")
    actual = set(value)
    missing = expected - actual
    extra = actual - expected
    if missing:
        raise ProofError(f"{path} is missing keys: {sorted(missing)}")
    if extra:
        raise ProofError(f"{path} has unexpected keys: {sorted(extra)}")


def validate_steps(raw_steps):
    """Validate every inference and return the available formulas after axiom 0."""
    if not isinstance(raw_steps, list):
        raise ProofError("steps must be a JSON array")
    if not raw_steps:
        raise ProofError("steps must contain at least one CD application")

    available = [AXIOM]

    for zero_based_index, raw_step in enumerate(raw_steps):
        path = f"steps[{zero_based_index}]"
        _expect_object_with_keys(raw_step, STEP_KEYS, path)

        parents = []
        for role in ("major", "minor"):
            parent = raw_step[role]
            if type(parent) is not int:
                raise ProofError(f"{path}.{role} must be a JSON integer")
            # At array position j, the step's own index is j + 1, so the
            # legal earlier indices are exactly 0 through j.
            if parent < 0 or parent > zero_based_index:
                raise ProofError(
                    f"{path}.{role}={parent} is not an earlier step; "
                    f"valid indices are 0 through {zero_based_index}"
                )
            parents.append(parent)

        major_index, minor_index = parents
        try:
            expected = condensed_detachment(
                available[major_index], available[minor_index]
            )
        except ProofError as error:
            raise ProofError(f"{path}: {error}") from None

        try:
            submitted = parse_formula(raw_step["conclusion"])
        except ProofError as error:
            raise ProofError(f"{path}.conclusion: {error}") from None

        if not _is_alpha_equivalent(submitted, expected):
            raise ProofError(
                f"{path}.conclusion is not the computed CD result up to "
                "consistent variable renaming"
            )

        available.append(expected)

    return available[1:]


def validate_document(document):
    _expect_object_with_keys(document, {"steps"}, "root")
    derived = validate_steps(document["steps"])
    if not establishes_target(derived[-1]):
        raise ProofError(
            "the final formula does not establish the required target "
            f"{TARGET_TEXT}"
        )
    return len(derived)


def _object_without_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProofError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(constant):
    raise ProofError(f"invalid JSON constant {constant!r}")


def load_document(path=PROOF_PATH):
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ProofError(f"cannot read proof.json: {error}") from None
    except UnicodeError as error:
        raise ProofError(f"proof.json is not valid UTF-8: {error}") from None

    try:
        return json.loads(
            text,
            object_pairs_hook=_object_without_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as error:
        raise ProofError(
            f"invalid JSON at line {error.lineno}, column {error.colno}: "
            f"{error.msg}"
        ) from None
    except RecursionError:
        raise ProofError("JSON nesting is too deep") from None


AXIOM = parse_formula(AXIOM_TEXT)
TARGET = parse_formula(TARGET_TEXT)

# This is the independently calculated MGT of D(0, 0). It gives the negative
# tests a small valid certificate that does not depend on the reference proof.
FIRST_D00_CONCLUSION = (
    "((((x0 -> x1) -> (x2 -> x1)) -> (x1 -> x3)) -> "
    "(x4 -> (x1 -> x3)))"
)


def _first_step():
    return {
        "major": 0,
        "minor": 0,
        "conclusion": FIRST_D00_CONCLUSION,
    }


class CondensedDetachmentCheckerSelfTest(unittest.TestCase):
    def test_first_axiom_self_application_is_valid_and_renames_apart(self):
        derived = validate_steps([_first_step()])
        self.assertEqual(len(derived), 1)

    def test_tampered_conclusion_is_rejected(self):
        step = _first_step()
        step["conclusion"] = "(x0 -> x0)"
        with self.assertRaisesRegex(ProofError, "conclusion"):
            validate_steps([step])

    def test_forward_or_self_reference_is_rejected(self):
        step = _first_step()
        step["major"] = 1
        with self.assertRaisesRegex(ProofError, "not an earlier step"):
            validate_steps([step])

    def test_failed_unification_and_occurs_check_are_rejected(self):
        with self.assertRaisesRegex(ProofError, "cannot be unified"):
            condensed_detachment(
                parse_formula("((P -> Q) -> R)"),
                parse_formula("~S"),
            )
        substitution = {}
        self.assertFalse(
            unify(
                parse_formula("x"),
                parse_formula("(x -> y)"),
                substitution,
            )
        )

    def test_target_matching_allows_alpha_renaming_only_when_sound(self):
        alpha_target = parse_formula(
            "((p -> q) -> ((q -> r) -> (p -> r)))"
        )
        self.assertTrue(establishes_target(alpha_target))
        wrong = parse_formula(
            "((p -> q) -> ((r -> q) -> (p -> r)))"
        )
        self.assertFalse(establishes_target(wrong))


class LCL073AcceptanceTest(unittest.TestCase):
    def test_complete_legal_proof_of_the_required_theorem(self):
        try:
            document = load_document()
            step_count = validate_document(document)
        except ProofError as error:
            self.fail(str(error))
        self.assertGreater(step_count, 0)


if __name__ == "__main__":
    unittest.main()
