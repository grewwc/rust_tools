"""Acceptance checks for independently constructed classical Hilbert proofs."""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
PROOF_PATH = ROOT / "proof.json"
WHITESPACE = " \t\r\n"
METAVARIABLES = {"A", "B", "C"}


class ProofError(ValueError):
    pass


def _is_letter(char):
    return "A" <= char <= "Z" or "a" <= char <= "z"


def _is_digit(char):
    return "0" <= char <= "9"


def parse_formula(text):
    """Return a hashable AST: atom, not, or imp tuples."""
    if not isinstance(text, str):
        raise ProofError("formula must be a JSON string")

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
                _is_letter(text[end]) or _is_digit(text[end]) or text[end] == "_"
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
            raise ProofError(f"unexpected token {token!r} at position {position}")

        position += 1
        return ("atom", token)

    try:
        formula = parse()
    except RecursionError:
        raise ProofError("formula is nested too deeply") from None
    if position != len(tokens):
        raise ProofError(f"unexpected trailing token {tokens[position]!r}")
    return formula


def _schema(text):
    return parse_formula(text)


AXIOMS = (
    _schema("(A -> (B -> A))"),
    _schema("((A -> (B -> C)) -> ((A -> B) -> (A -> C)))"),
    _schema("((~B -> ~A) -> ((~B -> A) -> B))"),
)
TARGETS = {
    "double_negation_elimination": parse_formula("(~~P -> P)"),
    "peirce_law": parse_formula("(((P -> Q) -> P) -> P)"),
}


def _matches(schema, formula, substitution):
    if schema[0] == "atom" and schema[1] in METAVARIABLES:
        name = schema[1]
        previous = substitution.get(name)
        if previous is None:
            substitution[name] = formula
            return True
        return previous == formula

    if schema[0] != formula[0]:
        return False
    if schema[0] == "atom":
        return schema == formula
    if schema[0] == "not":
        return _matches(schema[1], formula[1], substitution)
    return _matches(schema[1], formula[1], substitution) and _matches(
        schema[2], formula[2], substitution
    )


def is_axiom(formula):
    try:
        return any(_matches(axiom, formula, {}) for axiom in AXIOMS)
    except RecursionError:
        return False


def validate_proof(name, raw_lines):
    if not isinstance(raw_lines, list):
        raise ProofError(f"{name}: value must be an array")
    if not raw_lines:
        raise ProofError(f"{name}: proof must not be empty")

    previous = []
    known = set()

    for line_index, raw_formula in enumerate(raw_lines, start=1):
        try:
            formula = parse_formula(raw_formula)
        except ProofError as error:
            raise ProofError(f"{name} line {line_index}: {error}") from None

        justified = is_axiom(formula)
        if not justified:
            for major in previous:
                if major[0] == "imp" and major[1] in known:
                    inferred = major[2]
                    if inferred == formula:
                        justified = True
                        break

        if not justified:
            raise ProofError(
                f"{name} line {line_index}: not an axiom instance and not "
                "derivable by modus ponens from earlier lines"
            )

        previous.append(formula)
        known.add(formula)

    if previous[-1] != TARGETS[name]:
        raise ProofError(f"{name}: final line is not the required theorem")


def validate_document(document):
    if not isinstance(document, dict):
        raise ProofError("proof.json root must be an object")
    if set(document) != {"proofs"}:
        raise ProofError("root object must contain exactly the key 'proofs'")

    proofs = document["proofs"]
    if not isinstance(proofs, dict):
        raise ProofError("'proofs' must be an object")
    if set(proofs) != set(TARGETS):
        required = ", ".join(sorted(TARGETS))
        raise ProofError(f"'proofs' must contain exactly the keys {required}")

    for name, target in TARGETS.items():
        validate_proof(name, proofs[name])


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


class HilbertProofAcceptanceTest(unittest.TestCase):
    def test_complete_valid_proofs_for_both_theorems(self):
        try:
            validate_document(load_document())
        except ProofError as error:
            self.fail(str(error))


if __name__ == "__main__":
    unittest.main()
