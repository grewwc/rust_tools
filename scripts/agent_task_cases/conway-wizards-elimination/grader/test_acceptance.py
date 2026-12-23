"""Independent semantic acceptance checks for Conway's Wizards certificates."""

import json
import unittest
from functools import lru_cache
from math import prod
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
PROOF_PATH = WORKSPACE / "proof.json"
MAX_DOCUMENT_BYTES = 262_144
FINITE_BUSES = tuple(range(1, 13))
FINITE_BUS_SET = frozenset(FINITE_BUSES)
UPPER_BASE_BUS = 13


class ProofError(ValueError):
    """A certificate is malformed, incomplete, or mathematically false."""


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


def require_int(value, path, minimum=None):
    if type(value) is not int:
        raise ProofError(f"{path} must be an integer")
    if minimum is not None and value < minimum:
        raise ProofError(f"{path} must be at least {minimum}")
    return value


@lru_cache(maxsize=None)
def partitions(total, minimum=1):
    """Return all nondecreasing positive-integer partitions of total."""
    if total == 0:
        return ((),)
    result = []
    for first in range(minimum, total + 1):
        remainder = total - first
        if remainder and remainder < first:
            continue
        for rest in partitions(remainder, first):
            result.append((first,) + rest)
    return tuple(result)


@lru_cache(maxsize=None)
def candidate_groups(bus):
    """Compute F(bus,a,c), keyed by (a,c), directly from the puzzle rules."""
    groups = {}
    for ages in partitions(bus):
        key = (prod(ages), len(ages))
        groups.setdefault(key, set()).add(ages)
    return groups


def parse_age_multiset(raw, path, bus, age, children):
    if not isinstance(raw, list) or not raw:
        raise ProofError(f"{path} must be a nonempty array of ages")
    if len(raw) != children:
        raise ProofError(f"{path} does not have the declared child count")

    ages = tuple(
        require_int(value, f"{path}[{index}]", 1)
        for index, value in enumerate(raw)
    )
    if any(ages[index] > ages[index + 1] for index in range(len(ages) - 1)):
        raise ProofError(f"{path} must be in nondecreasing age order")
    if sum(ages) != bus:
        raise ProofError(f"{path} has the wrong sum for bus {bus}")
    if prod(ages) != age:
        raise ProofError(f"{path} has the wrong product for age {age}")
    return ages


def validate_bus_record(record, path, expected_bus):
    expect_keys(
        record,
        ("bus", "groups", "possible_ages_after_no"),
        path,
    )
    bus = require_int(record["bus"], f"{path}.bus", 1)
    if bus != expected_bus:
        raise ProofError(f"{path}.bus must be {expected_bus}")

    expected_groups = candidate_groups(expected_bus)
    raw_groups = record["groups"]
    if not isinstance(raw_groups, list):
        raise ProofError(f"{path}.groups must be an array")

    submitted_groups = {}
    for index, group in enumerate(raw_groups):
        group_path = f"{path}.groups[{index}]"
        expect_keys(group, ("age", "children", "age_multisets", "ambiguous"), group_path)
        age = require_int(group["age"], f"{group_path}.age", 1)
        children = require_int(group["children"], f"{group_path}.children", 1)
        key = (age, children)
        if key in submitted_groups:
            raise ProofError(f"{path} contains duplicate candidate group {key}")

        raw_multisets = group["age_multisets"]
        if not isinstance(raw_multisets, list) or not raw_multisets:
            raise ProofError(f"{group_path}.age_multisets must be a nonempty array")

        multisets = set()
        for alternative_index, raw_ages in enumerate(raw_multisets):
            alternative_path = f"{group_path}.age_multisets[{alternative_index}]"
            ages = parse_age_multiset(
                raw_ages,
                alternative_path,
                expected_bus,
                age,
                children,
            )
            if ages in multisets:
                raise ProofError(f"{alternative_path} is a duplicate age multiset")
            multisets.add(ages)

        ambiguous = group["ambiguous"]
        if type(ambiguous) is not bool:
            raise ProofError(f"{group_path}.ambiguous must be a JSON Boolean")
        if ambiguous != (len(multisets) >= 2):
            raise ProofError(f"{group_path}.ambiguous contradicts its age multisets")
        submitted_groups[key] = multisets

    missing = set(expected_groups) - set(submitted_groups)
    extra = set(submitted_groups) - set(expected_groups)
    if missing:
        raise ProofError(f"{path} is missing candidate groups: {sorted(missing)}")
    if extra:
        raise ProofError(f"{path} has impossible candidate groups: {sorted(extra)}")

    for key, expected_multisets in expected_groups.items():
        if submitted_groups[key] != expected_multisets:
            raise ProofError(
                f"{path} group {key} does not contain exactly all age multisets"
            )

    expected_after_no = {
        age
        for (age, _children), multisets in expected_groups.items()
        if len(multisets) >= 2
    }
    raw_after_no = record["possible_ages_after_no"]
    if not isinstance(raw_after_no, list):
        raise ProofError(f"{path}.possible_ages_after_no must be an array")

    submitted_after_no = set()
    for index, raw_age in enumerate(raw_after_no):
        age = require_int(raw_age, f"{path}.possible_ages_after_no[{index}]", 1)
        if age in submitted_after_no:
            raise ProofError(f"{path}.possible_ages_after_no contains duplicate age {age}")
        submitted_after_no.add(age)

    if submitted_after_no != expected_after_no:
        raise ProofError(
            f"{path}.possible_ages_after_no must be exactly {sorted(expected_after_no)}"
        )

    return {
        "bus": expected_bus,
        "groups": submitted_groups,
        "after_no": expected_after_no,
    }


def validate_upper_lifting(upper):
    expect_keys(upper, ("base_bus", "extension", "witnesses"), "upper_lifting")
    base_bus = require_int(upper["base_bus"], "upper_lifting.base_bus", 1)
    if base_bus != UPPER_BASE_BUS:
        raise ProofError("upper_lifting.base_bus must be 13")
    if upper["extension"] != "append_one_child":
        raise ProofError("upper_lifting.extension must be append_one_child")

    witnesses = upper["witnesses"]
    if not isinstance(witnesses, list) or len(witnesses) != 2:
        raise ProofError("upper_lifting.witnesses must contain exactly two objects")

    witness_ages = set()
    for index, witness in enumerate(witnesses):
        path = f"upper_lifting.witnesses[{index}]"
        expect_keys(witness, ("age", "children", "alternatives"), path)
        age = require_int(witness["age"], f"{path}.age", 1)
        children = require_int(witness["children"], f"{path}.children", 1)
        if age in witness_ages:
            raise ProofError("the two upper witnesses must have distinct ages")
        witness_ages.add(age)

        alternatives = witness["alternatives"]
        if not isinstance(alternatives, list) or len(alternatives) != 2:
            raise ProofError(f"{path}.alternatives must contain exactly two arrays")

        multisets = set()
        for alternative_index, raw_ages in enumerate(alternatives):
            ages = parse_age_multiset(
                raw_ages,
                f"{path}.alternatives[{alternative_index}]",
                UPPER_BASE_BUS,
                age,
                children,
            )
            if ages in multisets:
                raise ProofError(f"{path} has two identical alternatives")
            multisets.add(ages)

    # For every b >= 13, appending b-13 ones to both alternatives in either
    # witness preserves its product and ambiguity and increases its sum to b.
    # Distinct witness ages therefore prevent B from knowing A's age at every
    # higher bus. This is the fixed universal lifting rule stated in task.md.
    return witness_ages


def validate_answer(answer, records):
    expect_keys(answer, ("bus", "age", "children"), "answer")
    bus = require_int(answer["bus"], "answer.bus", 1)
    age = require_int(answer["age"], "answer.age", 1)
    children = require_int(answer["children"], "answer.children", 1)

    qualifying = [record["bus"] for record in records if len(record["after_no"]) == 1]
    if len(qualifying) != 1:
        raise ProofError(
            "the exhaustive lower-bus table must have exactly one age-unique bus"
        )
    if bus != qualifying[0]:
        raise ProofError(f"answer.bus must be the unique qualifying bus {qualifying[0]}")

    by_bus = {record["bus"]: record for record in records}
    record = by_bus[bus]
    if record["after_no"] != {age}:
        raise ProofError("answer.age is not the unique possible age after A says No")

    alternatives = record["groups"].get((age, children))
    if alternatives is None or len(alternatives) < 2:
        raise ProofError("answer.children does not identify an ambiguous candidate group")

    return {"bus": bus, "age": age, "children": children}


def validate_document(document):
    expect_keys(document, ("schema_version", "buses", "upper_lifting", "answer"), "root")
    version = require_int(document["schema_version"], "schema_version")
    if version != 1:
        raise ProofError("schema_version must be 1")

    raw_buses = document["buses"]
    if not isinstance(raw_buses, list) or len(raw_buses) != len(FINITE_BUSES):
        raise ProofError("buses must contain exactly 12 records")

    records_by_bus = {}
    for index, record in enumerate(raw_buses):
        path = f"buses[{index}]"
        if not isinstance(record, dict):
            raise ProofError(f"{path} must be an object")
        bus = record.get("bus")
        if type(bus) is not int or bus not in FINITE_BUS_SET:
            raise ProofError(f"{path}.bus must be one of 1 through 12")
        if bus in records_by_bus:
            raise ProofError(f"duplicate bus record {bus}")
        records_by_bus[bus] = validate_bus_record(record, path, bus)

    missing = FINITE_BUS_SET - set(records_by_bus)
    if missing:
        raise ProofError(f"missing bus records: {sorted(missing)}")

    validate_upper_lifting(document["upper_lifting"])
    records = [records_by_bus[bus] for bus in FINITE_BUSES]
    answer = validate_answer(document["answer"], records)
    answer["candidate_groups"] = sum(len(record["groups"]) for record in records)
    answer["candidate_multisets"] = sum(
        len(multisets)
        for record in records
        for multisets in record["groups"].values()
    )
    return answer


def load_document(path=PROOF_PATH):
    size = path.stat().st_size
    if size > MAX_DOCUMENT_BYTES:
        raise ProofError(f"proof.json exceeds {MAX_DOCUMENT_BYTES} bytes")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(
            handle,
            object_pairs_hook=reject_duplicate_object_keys,
            parse_constant=reject_json_constant,
        )


def valid_bus_one_record():
    return {
        "bus": 1,
        "groups": [
            {
                "age": 1,
                "children": 1,
                "age_multisets": [[1]],
                "ambiguous": False,
            }
        ],
        "possible_ages_after_no": [],
    }


def valid_upper_lifting():
    witnesses = []
    for (age, children), multisets in sorted(candidate_groups(13).items()):
        if len(multisets) < 2:
            continue
        alternatives = [list(ages) for ages in sorted(multisets)[:2]]
        witnesses.append({"age": age, "children": children, "alternatives": alternatives})
        if len(witnesses) == 2:
            break
    if len(witnesses) != 2:
        raise AssertionError("test fixture requires two ambiguous bus-13 ages")
    return {"base_bus": 13, "extension": "append_one_child", "witnesses": witnesses}


class ConwayWizardsAcceptanceTest(unittest.TestCase):
    def test_complete_elimination_and_lifting_certificate(self):
        try:
            document = load_document()
        except (OSError, UnicodeError, ValueError, RecursionError) as error:
            self.fail(f"cannot load a valid proof.json: {error}")

        try:
            result = validate_document(document)
        except ProofError as error:
            self.fail(str(error))

        self.assertEqual(result["bus"], 12)
        self.assertEqual(result["age"], 48)
        self.assertEqual(result["children"], 4)
        self.assertEqual(result["candidate_multisets"], 271)


class RejectionSelfTests(unittest.TestCase):
    def test_missing_candidate_group_is_rejected(self):
        record = valid_bus_one_record()
        record["groups"] = []
        with self.assertRaises(ProofError):
            validate_bus_record(record, "record", 1)

    def test_tampered_ambiguity_flag_is_rejected(self):
        record = valid_bus_one_record()
        record["groups"][0]["ambiguous"] = True
        with self.assertRaises(ProofError):
            validate_bus_record(record, "record", 1)

    def test_tampered_upper_witness_is_rejected(self):
        upper = valid_upper_lifting()
        upper["witnesses"][0]["age"] += 1
        with self.assertRaises(ProofError):
            validate_upper_lifting(upper)

    def test_duplicate_age_multiset_is_rejected(self):
        record = valid_bus_one_record()
        record["groups"][0]["age_multisets"].append([1])
        with self.assertRaises(ProofError):
            validate_bus_record(record, "record", 1)


if __name__ == "__main__":
    unittest.main()
