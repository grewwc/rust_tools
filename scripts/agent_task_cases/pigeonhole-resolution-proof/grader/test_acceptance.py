"""Independent acceptance checks for two formal resolution refutations."""

import json
import unittest
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
PROOF_PATH = WORKSPACE / "resolution_proof.json"

# Literals in every clause are ordered by these per-problem variable ranks.
VARIABLE_ORDER = {
    "pigeonhole_4_3": [
        "p1h1", "p1h2", "p1h3",
        "p2h1", "p2h2", "p2h3",
        "p3h1", "p3h2", "p3h3",
        "p4h1", "p4h2", "p4h3",
    ],
    "odd_xor_cycle_7": list("abcdefg"),
}

# The ordered input clause lists are part of the task contract. Parent indices
# in submitted proofs refer to these lists, never to clauses supplied by the
# candidate document.
PROBLEMS = {
    "pigeonhole_4_3": [
        ["p1h1", "p1h2", "p1h3"],
        ["p2h1", "p2h2", "p2h3"],
        ["p3h1", "p3h2", "p3h3"],
        ["p4h1", "p4h2", "p4h3"],
        ["-p1h1", "-p2h1"],
        ["-p1h1", "-p3h1"],
        ["-p1h1", "-p4h1"],
        ["-p2h1", "-p3h1"],
        ["-p2h1", "-p4h1"],
        ["-p3h1", "-p4h1"],
        ["-p1h2", "-p2h2"],
        ["-p1h2", "-p3h2"],
        ["-p1h2", "-p4h2"],
        ["-p2h2", "-p3h2"],
        ["-p2h2", "-p4h2"],
        ["-p3h2", "-p4h2"],
        ["-p1h3", "-p2h3"],
        ["-p1h3", "-p3h3"],
        ["-p1h3", "-p4h3"],
        ["-p2h3", "-p3h3"],
        ["-p2h3", "-p4h3"],
        ["-p3h3", "-p4h3"],
    ],
    "odd_xor_cycle_7": [
        ["a", "b"],
        ["-a", "-b"],
        ["b", "c"],
        ["-b", "-c"],
        ["c", "d"],
        ["-c", "-d"],
        ["d", "e"],
        ["-d", "-e"],
        ["e", "f"],
        ["-e", "-f"],
        ["f", "g"],
        ["-f", "-g"],
        ["a", "g"],
        ["-a", "-g"],
    ],
}

STEP_KEYS = {"parents", "pivot", "resolvent"}


class ProofError(ValueError):
    """A submitted proof does not satisfy the output or resolution contract."""


def reject_duplicate_object_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProofError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def reject_json_constant(value):
    raise ProofError(f"invalid JSON constant {value!r}")


def variable_name(literal):
    return literal[1:] if literal.startswith("-") else literal


def expect_object_with_keys(value, expected_keys, path):
    if not isinstance(value, dict):
        raise ProofError(f"{path} must be a JSON object")
    actual_keys = set(value)
    missing = expected_keys - actual_keys
    extra = actual_keys - expected_keys
    if extra:
        raise ProofError(f"{path} has unexpected keys: {sorted(extra)}")
    if missing:
        raise ProofError(f"{path} is missing keys: {sorted(missing)}")


def validate_clause(clause, ranks, path):
    if not isinstance(clause, list):
        raise ProofError(f"{path} must be a JSON array")

    for index, literal in enumerate(clause):
        if not isinstance(literal, str):
            raise ProofError(f"{path}[{index}] must be a literal string")
        name = variable_name(literal)
        if name not in ranks or literal not in (name, "-" + name):
            raise ProofError(f"{path}[{index}] uses an invalid literal {literal!r}")

    if len(set(clause)) != len(clause):
        raise ProofError(f"{path} contains a duplicate literal")

    names = [variable_name(literal) for literal in clause]
    if len(set(names)) != len(names):
        raise ProofError(f"{path} is tautological because it contains both polarities")

    canonical = sorted(clause, key=lambda literal: ranks[variable_name(literal)])
    if clause != canonical:
        raise ProofError(f"{path} is not in canonical variable order; expected {canonical}")


def compute_resolvent(first, second, pivot, ranks, path):
    positive = pivot
    negative = "-" + pivot
    opposite = (
        positive in first and negative in second
    ) or (
        negative in first and positive in second
    )
    if not opposite:
        raise ProofError(
            f"{path} parents do not contain opposite polarities of pivot {pivot!r}"
        )

    remaining = []
    for parent in (first, second):
        remaining.extend(
            literal
            for literal in parent
            if literal != positive and literal != negative
        )

    unique = set(remaining)
    names = [variable_name(literal) for literal in unique]
    if len(names) != len(set(names)):
        raise ProofError(f"{path} would produce a tautological resolvent")
    return sorted(unique, key=lambda literal: ranks[variable_name(literal)])


def validate_proof(problem_id, proof):
    path = f"proofs.{problem_id}"
    expect_object_with_keys(proof, {"steps"}, path)
    steps = proof["steps"]
    if not isinstance(steps, list):
        raise ProofError(f"{path}.steps must be a JSON array")
    if not steps:
        raise ProofError(f"{path}.steps must contain at least one resolution step")

    ranks = {name: index for index, name in enumerate(VARIABLE_ORDER[problem_id])}
    input_clauses = PROBLEMS[problem_id]
    for index, clause in enumerate(input_clauses):
        validate_clause(clause, ranks, f"fixed input {problem_id}[{index}]")

    # Each entry is either a fixed input or a clause derived by an earlier step.
    available = [list(clause) for clause in input_clauses]
    input_count = len(input_clauses)

    for index, step in enumerate(steps):
        step_path = f"{path}.steps[{index}]"
        expect_object_with_keys(step, STEP_KEYS, step_path)

        parents = step["parents"]
        if not isinstance(parents, list) or len(parents) != 2:
            raise ProofError(f"{step_path}.parents must be an array of exactly two indices")
        for position, parent_index in enumerate(parents):
            if type(parent_index) is not int:
                raise ProofError(f"{step_path}.parents[{position}] must be an integer")
            if parent_index < 0 or parent_index >= input_count + index:
                raise ProofError(
                    f"{step_path}.parents[{position}]={parent_index} is out of range; "
                    f"valid earlier indices are 0 through {input_count + index - 1}"
                )
        if parents[0] == parents[1]:
            raise ProofError(f"{step_path}.parents must refer to two distinct clauses")

        pivot = step["pivot"]
        if not isinstance(pivot, str) or pivot not in ranks:
            raise ProofError(f"{step_path}.pivot must be a variable of this problem")

        first = available[parents[0]]
        second = available[parents[1]]
        expected = compute_resolvent(first, second, pivot, ranks, step_path)

        resolvent = step["resolvent"]
        validate_clause(resolvent, ranks, f"{step_path}.resolvent")
        if resolvent != expected:
            raise ProofError(
                f"{step_path}.resolvent is incorrect for pivot {pivot!r}: "
                f"expected {expected}, got {resolvent}"
            )
        available.append(list(resolvent))

    if steps[-1]["resolvent"] != []:
        raise ProofError(f"{path} must end with a step whose resolvent is the empty clause")


def validate_document(document):
    expect_object_with_keys(document, {"proofs"}, "root")
    proofs = document["proofs"]
    if not isinstance(proofs, dict):
        raise ProofError("root.proofs must be a JSON object")

    expected_ids = set(PROBLEMS)
    actual_ids = set(proofs)
    missing = expected_ids - actual_ids
    unknown = actual_ids - expected_ids
    if missing:
        raise ProofError(f"proofs is missing problem IDs: {sorted(missing)}")
    if unknown:
        raise ProofError(f"proofs contains unknown problem IDs: {sorted(unknown)}")

    total_steps = 0
    for problem_id in PROBLEMS:
        validate_proof(problem_id, proofs[problem_id])
        total_steps += len(proofs[problem_id]["steps"])
    return total_steps


class PigeonholeResolutionAcceptanceTest(unittest.TestCase):
    def test_every_problem_has_a_complete_legal_refutation(self):
        try:
            with PROOF_PATH.open("r", encoding="utf-8") as handle:
                document = json.load(
                    handle,
                    object_pairs_hook=reject_duplicate_object_keys,
                    parse_constant=reject_json_constant,
                )
        except (OSError, UnicodeError, ValueError) as error:
            self.fail(f"cannot load a valid resolution_proof.json: {error}")

        try:
            total_steps = validate_document(document)
        except ProofError as error:
            self.fail(str(error))
        self.assertGreater(total_steps, 0)


if __name__ == "__main__":
    unittest.main()
