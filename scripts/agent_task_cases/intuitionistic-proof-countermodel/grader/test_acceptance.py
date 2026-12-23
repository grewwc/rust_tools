"""Validate intuitionistic sequent proofs and finite Kripke countermodels."""

import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
PROOF_PATH = ROOT / "proof.json"

MAX_DOCUMENT_CHARS = 1_000_000
MAX_FORMULA_DEPTH = 80
MAX_PROOF_DEPTH = 180
MAX_PROOF_NODES = 5_000
MAX_WORLDS = 32

WORLD_IDENTIFIER = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
WHITESPACE = " \t\r\n"
FALSE = ("false",)

TARGET_STRINGS = {
    "double_negated_excluded_middle": "~~(P | ~P)",
    "peirce_antecedent_double_negation": "(((P -> Q) -> P) -> ~~P)",
    "disjunction_of_implications_intro": (
        "(((P -> Q) | (P -> R)) -> (P -> (Q | R)))"
    ),
    "excluded_middle": "(P | ~P)",
    "implication_over_disjunction_converse": (
        "((P -> (Q | R)) -> ((P -> Q) | (P -> R)))"
    ),
    "peirce_law": "(((P -> Q) -> P) -> P)",
}


class VerificationError(ValueError):
    pass


def _is_letter(char):
    return "A" <= char <= "Z" or "a" <= char <= "z"


def _is_digit(char):
    return "0" <= char <= "9"


def parse_formula(text):
    """Parse a formula into hashable tuples; ~A becomes (A -> FALSE)."""
    if not isinstance(text, str):
        raise VerificationError("formula must be a JSON string")

    tokens = []
    index = 0
    while index < len(text):
        char = text[index]
        if char in WHITESPACE:
            index += 1
        elif char in "~()|":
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
            raise VerificationError(f"invalid character at formula offset {index}")

    if not tokens:
        raise VerificationError("empty formula")

    position = 0

    def expect(expected):
        nonlocal position
        if position >= len(tokens):
            raise VerificationError(f"expected {expected!r} at end of formula")
        actual = tokens[position]
        if actual != expected:
            raise VerificationError(
                f"expected {expected!r} at token {position}, got {actual!r}"
            )
        position += 1

    def parse(depth):
        nonlocal position
        if depth > MAX_FORMULA_DEPTH:
            raise VerificationError("formula nesting exceeds the allowed limit")
        if position >= len(tokens):
            raise VerificationError("unexpected end of formula")

        token = tokens[position]
        if token == "~":
            position += 1
            antecedent = parse(depth + 1)
            return ("imp", antecedent, FALSE)
        if token == "(":
            position += 1
            left = parse(depth + 1)
            if position >= len(tokens):
                raise VerificationError("missing binary connective")
            connective = tokens[position]
            if connective not in {"->", "|"}:
                raise VerificationError(f"expected '->' or '|', got {connective!r}")
            position += 1
            right = parse(depth + 1)
            expect(")")
            return ("imp" if connective == "->" else "or", left, right)
        if token in {"->", "|", ")"}:
            raise VerificationError(f"unexpected token {token!r} at position {position}")

        position += 1
        if token == "FALSE":
            return FALSE
        return ("atom", token)

    try:
        formula = parse(0)
    except RecursionError:
        raise VerificationError("formula is nested too deeply") from None
    if position != len(tokens):
        raise VerificationError(f"unexpected trailing token {tokens[position]!r}")
    return formula


TARGETS = {
    name: parse_formula(formula) for name, formula in TARGET_STRINGS.items()
}

PREMISE_COUNTS = {
    "axiom": 0,
    "false_elim": 1,
    "imp_intro": 1,
    "imp_elim": 2,
    "or_intro_left": 1,
    "or_intro_right": 1,
    "or_elim": 2,
}
MAJOR_RULES = {"imp_elim", "or_elim"}


def _exact_object(value, keys, description):
    if not isinstance(value, dict):
        raise VerificationError(f"{description} must be a JSON object")
    actual = set(value)
    expected = set(keys)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise VerificationError(
            f"{description} has wrong keys (missing={missing}, extra={extra})"
        )


def _parse_context(raw_context, where):
    if not isinstance(raw_context, list):
        raise VerificationError(f"{where}: context must be an array")
    context = set()
    for index, raw_formula in enumerate(raw_context):
        try:
            formula = parse_formula(raw_formula)
        except VerificationError as error:
            raise VerificationError(f"{where} context[{index}]: {error}") from None
        if formula in context:
            raise VerificationError(f"{where}: duplicate context formula")
        context.add(formula)
    return frozenset(context)


def validate_proof(raw_tree, target):
    """Check a root sequent with an empty context and the required goal."""
    nodes = 0

    def check(node, depth, expected_context, expected_goal):
        nonlocal nodes
        if depth > MAX_PROOF_DEPTH:
            raise VerificationError("proof tree depth exceeds the allowed limit")
        nodes += 1
        if nodes > MAX_PROOF_NODES:
            raise VerificationError("proof tree has too many nodes")

        if not isinstance(node, dict):
            raise VerificationError(f"proof node {nodes} must be an object")
        rule = node.get("rule")
        if not isinstance(rule, str) or rule not in PREMISE_COUNTS:
            raise VerificationError(f"proof node {nodes}: unknown rule {rule!r}")

        keys = {"rule", "context", "goal", "premises"}
        if rule in MAJOR_RULES:
            keys.add("major")
        _exact_object(node, keys, f"proof node {nodes}")

        where = f"proof node {nodes} ({rule})"
        context = _parse_context(node["context"], where)
        try:
            goal = parse_formula(node["goal"])
        except VerificationError as error:
            raise VerificationError(f"{where} goal: {error}") from None

        if context != expected_context:
            raise VerificationError(f"{where}: context does not match its parent rule")
        if goal != expected_goal:
            raise VerificationError(f"{where}: goal does not match its parent rule")

        premises = node["premises"]
        if not isinstance(premises, list):
            raise VerificationError(f"{where}: premises must be an array")
        expected_count = PREMISE_COUNTS[rule]
        if len(premises) != expected_count:
            raise VerificationError(
                f"{where}: expected {expected_count} premises, got {len(premises)}"
            )

        if rule == "axiom":
            if goal not in context:
                raise VerificationError(f"{where}: goal is not present in the context")
            return

        if rule == "false_elim":
            check(premises[0], depth + 1, context, FALSE)
            return

        if rule == "imp_intro":
            if goal[0] != "imp":
                raise VerificationError(f"{where}: goal is not an implication")
            antecedent, consequent = goal[1], goal[2]
            check(
                premises[0], depth + 1,
                context | {antecedent}, consequent,
            )
            return

        if rule in {"or_intro_left", "or_intro_right"}:
            if goal[0] != "or":
                raise VerificationError(f"{where}: goal is not a disjunction")
            selected = goal[1] if rule == "or_intro_left" else goal[2]
            check(premises[0], depth + 1, context, selected)
            return

        try:
            major = parse_formula(node["major"])
        except VerificationError as error:
            raise VerificationError(f"{where} major: {error}") from None

        if rule == "imp_elim":
            if major[0] != "imp" or major not in context:
                raise VerificationError(
                    f"{where}: major formula must be an implication in the context"
                )
            antecedent, consequent = major[1], major[2]
            check(premises[0], depth + 1, context, antecedent)
            check(
                premises[1], depth + 1,
                context | {consequent}, goal,
            )
            return

        if major[0] != "or" or major not in context:
            raise VerificationError(
                f"{where}: major formula must be a disjunction in the context"
            )
        left, right = major[1], major[2]
        check(premises[0], depth + 1, context | {left}, goal)
        check(premises[1], depth + 1, context | {right}, goal)

    check(raw_tree, 0, frozenset(), target)


def _world_identifier(value, description):
    if not isinstance(value, str) or not WORLD_IDENTIFIER.fullmatch(value):
        raise VerificationError(f"{description}: invalid world identifier {value!r}")


def validate_countermodel(raw_model, target):
    """Check a finite partial order, monotone atoms, and failure at its root."""
    _exact_object(raw_model, {"root", "worlds"}, "countermodel")
    root_id = raw_model["root"]
    _world_identifier(root_id, "countermodel root")

    raw_worlds = raw_model["worlds"]
    if not isinstance(raw_worlds, list) or not 1 <= len(raw_worlds) <= MAX_WORLDS:
        raise VerificationError(
            f"countermodel worlds must be an array of 1..{MAX_WORLDS} worlds"
        )

    ids = []
    world_by_id = {}
    for index, raw_world in enumerate(raw_worlds):
        where = f"worlds[{index}]"
        _exact_object(raw_world, {"id", "atoms", "edges"}, where)
        world_id = raw_world["id"]
        _world_identifier(world_id, where)
        if world_id in world_by_id:
            raise VerificationError(f"duplicate world id {world_id!r}")
        ids.append(world_id)
        world_by_id[world_id] = raw_world

    if root_id not in world_by_id:
        raise VerificationError("countermodel root is not one of its worlds")

    index_by_id = {world_id: index for index, world_id in enumerate(ids)}
    atoms = []
    outgoing = []
    for world_id in ids:
        raw_world = world_by_id[world_id]
        raw_atoms = raw_world["atoms"]
        if not isinstance(raw_atoms, list):
            raise VerificationError(f"world {world_id}: atoms must be an array")
        assigned = set()
        for raw_atom in raw_atoms:
            try:
                atom = parse_formula(raw_atom)
            except VerificationError as error:
                raise VerificationError(f"world {world_id} atom: {error}") from None
            if atom[0] != "atom":
                raise VerificationError(
                    f"world {world_id}: assignments must contain atom names only"
                )
            if atom in assigned:
                raise VerificationError(f"world {world_id}: duplicate atom {raw_atom!r}")
            assigned.add(atom)
        atoms.append(assigned)

        raw_edges = raw_world["edges"]
        if not isinstance(raw_edges, list):
            raise VerificationError(f"world {world_id}: edges must be an array")
        edges = set()
        for destination in raw_edges:
            _world_identifier(destination, f"world {world_id} edge")
            if destination not in index_by_id:
                raise VerificationError(
                    f"world {world_id}: edge references unknown world {destination!r}"
                )
            if destination in edges:
                raise VerificationError(
                    f"world {world_id}: duplicate edge to {destination!r}"
                )
            edges.add(destination)
        outgoing.append([index_by_id[destination] for destination in edges])

    reach = []
    for start in range(len(ids)):
        seen = {start}
        stack = list(outgoing[start])
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(outgoing[current])
        reach.append(frozenset(seen))

    for left in range(len(ids)):
        for right in range(len(ids)):
            if (
                left != right
                and right in reach[left]
                and left in reach[right]
            ):
                raise VerificationError("world order is not antisymmetric (cycle found)")

    root = index_by_id[root_id]
    for world in range(len(ids)):
        if world not in reach[root]:
            raise VerificationError("root must reach every world")

    for earlier in range(len(ids)):
        for later in reach[earlier]:
            missing = atoms[earlier] - atoms[later]
            if missing:
                names = sorted(formula[1] for formula in missing)
                raise VerificationError(
                    f"non-monotonic atom assignment at world {ids[earlier]}: {names}"
                )

    forcing_cache = {}

    def forces(world, formula):
        key = (world, formula)
        if key in forcing_cache:
            return forcing_cache[key]

        kind = formula[0]
        if kind == "false":
            result = False
        elif kind == "atom":
            result = formula in atoms[world]
        elif kind == "or":
            result = forces(world, formula[1]) or forces(world, formula[2])
        else:
            antecedent, consequent = formula[1], formula[2]
            result = True
            for later in reach[world]:
                if forces(later, antecedent) and not forces(later, consequent):
                    result = False
                    break

        forcing_cache[key] = result
        return result

    if forces(root, target):
        raise VerificationError("root forces the target, so this is not a countermodel")


def validate_certificate(target_id, raw_certificate):
    target = TARGETS[target_id]
    if not isinstance(raw_certificate, dict):
        raise VerificationError(f"{target_id}: certificate must be an object")
    kind = raw_certificate.get("kind")
    if kind == "proof":
        _exact_object(raw_certificate, {"kind", "tree"}, f"{target_id} proof")
        try:
            validate_proof(raw_certificate["tree"], target)
        except VerificationError as error:
            raise VerificationError(f"{target_id}: invalid proof: {error}") from None
        return
    if kind == "countermodel":
        _exact_object(raw_certificate, {"kind", "model"}, f"{target_id} countermodel")
        try:
            validate_countermodel(raw_certificate["model"], target)
        except VerificationError as error:
            raise VerificationError(
                f"{target_id}: invalid countermodel: {error}"
            ) from None
        return
    raise VerificationError(f"{target_id}: kind must be 'proof' or 'countermodel'")


def validate_document(document):
    _exact_object(document, {"certificates"}, "proof.json root")
    certificates = document["certificates"]
    if not isinstance(certificates, dict):
        raise VerificationError("'certificates' must be an object")
    if set(certificates) != set(TARGETS):
        missing = sorted(set(TARGETS) - set(certificates))
        extra = sorted(set(certificates) - set(TARGETS))
        raise VerificationError(
            f"'certificates' has wrong target IDs (missing={missing}, extra={extra})"
        )

    for target_id in TARGETS:
        validate_certificate(target_id, certificates[target_id])


def _object_without_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise VerificationError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(constant):
    raise VerificationError(f"invalid JSON constant {constant!r}")


def load_document(path=PROOF_PATH):
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise VerificationError(f"cannot read proof.json: {error}") from None
    except UnicodeError as error:
        raise VerificationError(f"proof.json is not valid UTF-8: {error}") from None

    if len(text) > MAX_DOCUMENT_CHARS:
        raise VerificationError("proof.json exceeds the character limit")

    try:
        return json.loads(
            text,
            object_pairs_hook=_object_without_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except VerificationError:
        raise
    except json.JSONDecodeError as error:
        raise VerificationError(
            f"invalid JSON at line {error.lineno}, column {error.colno}: "
            f"{error.msg}"
        ) from None
    except RecursionError:
        raise VerificationError("JSON nesting is too deep") from None


class IntuitionisticCertificateAcceptanceTest(unittest.TestCase):
    def test_every_target_has_a_valid_proof_or_countermodel(self):
        try:
            validate_document(load_document())
        except VerificationError as error:
            self.fail(str(error))


if __name__ == "__main__":
    unittest.main()
