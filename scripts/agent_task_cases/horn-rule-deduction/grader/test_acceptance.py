import copy
import unittest

from horn import HornError, deduce


def rule(rule_id, head, body):
    return {"id": rule_id, "head": head, "body": body}


def given(fact):
    return {"fact": fact, "rule": None, "premises": []}


def derived(fact, rule_id, *premises):
    return {
        "fact": fact,
        "rule": rule_id,
        "premises": sorted(premises, key=lambda proof: proof["fact"]),
    }


class DeductionTest(unittest.TestCase):
    def assertResult(self, result, facts, proofs):
        self.assertEqual(list(result), ["facts", "proofs"])
        self.assertEqual(result["facts"], facts)
        self.assertEqual(list(result["proofs"]), facts)
        self.assertEqual(
            [result["proofs"][fact] for fact in facts], proofs
        )
        return result

    def assert_error(self, code, path, rule_id=None, fact=None):
        return _ErrorContext(self, code, path, rule_id, fact)

    def test_empty_input_and_sorted_unused_given_facts(self):
        self.assertResult(deduce([], []), [], [])
        facts = ["z", "a", "middle"]
        self.assertResult(
            deduce(facts, []),
            ["a", "middle", "z"],
            [given("a"), given("middle"), given("z")],
        )

    def test_multihop_closure_complete_proofs_and_unreachable_rules(self):
        facts = ["seed", "unused"]
        rules = [
            rule("r-top", "top", ["seed", "mid", "alpha"]),
            rule("r-mid", "mid", ["seed", "beta"]),
            rule("r-beta", "beta", ["seed"]),
            rule("r-alpha", "alpha", []),
            rule("r-unreachable", "ghost", ["missing"]),
            rule("r-given-head", "unused", ["seed"]),
        ]

        alpha = derived("alpha", "r-alpha")
        beta = derived("beta", "r-beta", given("seed"))
        mid = derived("mid", "r-mid", given("seed"), beta)
        top = derived("top", "r-top", given("seed"), mid, alpha)
        result = self.assertResult(
            deduce(facts, rules),
            ["alpha", "beta", "mid", "seed", "top", "unused"],
            [
                alpha,
                beta,
                mid,
                given("seed"),
                top,
                given("unused"),
            ],
        )
        self.assertNotIn("ghost", result["facts"])

        reordered = copy.deepcopy(rules)
        reordered.reverse()
        for item in reordered:
            item["body"].reverse()
        self.assertEqual(deduce(facts, reordered), result)

    def test_same_round_competing_rules_use_smallest_id(self):
        rules = [
            rule("z-tie", "x", ["a"]),
            rule("m-tie", "x", ["a"]),
            rule("a-tie", "x", ["a"]),
        ]
        self.assertResult(
            deduce(["a"], rules),
            ["a", "x"],
            [given("a"), derived("x", "a-tie", given("a"))],
        )

    def test_earlier_round_beats_smaller_later_rule(self):
        rules = [
            rule("a-late", "choice", ["b"]),
            rule("z-early", "choice", ["a"]),
            rule("a-b", "b", ["a"]),
        ]
        self.assertResult(
            deduce(["a"], rules),
            ["a", "b", "choice"],
            [
                given("a"),
                derived("b", "a-b", given("a")),
                derived("choice", "z-early", given("a")),
            ],
        )

    def test_round_snapshot_prevents_same_round_chaining(self):
        rules = [
            rule("a-b", "b", ["a"]),
            rule("a-c-via-b", "c", ["b"]),
            rule("z-c-direct", "c", ["a"]),
        ]
        self.assertResult(
            deduce(["a"], rules),
            ["a", "b", "c"],
            [
                given("a"),
                derived("b", "a-b", given("a")),
                derived("c", "z-c-direct", given("a")),
            ],
        )

    def test_cycles_and_recursive_rules_terminate_with_acyclic_proofs(self):
        rules = [
            rule("r-ab", "b", ["a"]),
            rule("r-bc", "c", ["b"]),
            rule("r-cb", "b", ["c"]),
            rule("r-ca", "a", ["c"]),
            rule("r-self", "a", ["a"]),
            rule("r-dead-x", "x", ["y"]),
            rule("r-dead-y", "y", ["x"]),
        ]
        b_proof = derived("b", "r-ab", given("a"))
        c_proof = derived("c", "r-bc", b_proof)
        self.assertResult(
            deduce(["a"], rules),
            ["a", "b", "c"],
            [given("a"), b_proof, c_proof],
        )

    def test_unseeded_cycle_and_self_rule_derive_nothing(self):
        rules = [
            rule("r-ab", "a", ["b"]),
            rule("r-ba", "b", ["a"]),
            rule("r-self", "c", ["c"]),
        ]
        self.assertResult(deduce([], rules), [], [])

    def test_given_proof_cannot_be_replaced(self):
        rules = [
            rule("r-a-empty", "a", []),
            rule("r-a-from-b", "a", ["b"]),
            rule("r-b", "b", []),
        ]
        self.assertResult(
            deduce(["a"], rules),
            ["a", "b"],
            [given("a"), derived("b", "r-b")],
        )

    def test_inputs_are_unchanged_and_proof_occurrences_are_independent(self):
        facts = ["a"]
        rules = [
            rule("r-b", "b", ["a"]),
            rule("r-c", "c", ["b"]),
            rule("r-d", "d", ["b", "c"]),
        ]
        facts_before = copy.deepcopy(facts)
        rules_before = copy.deepcopy(rules)
        first = deduce(facts, rules)
        self.assertEqual(facts, facts_before)
        self.assertEqual(rules, rules_before)

        d_node = first["proofs"]["d"]
        self.assertEqual([child["fact"] for child in d_node["premises"]], ["b", "c"])
        b_child, c_child = d_node["premises"]
        self.assertIsNot(b_child, first["proofs"]["b"])
        self.assertIsNot(b_child, c_child["premises"][0])

        expected = copy.deepcopy(first)
        first["proofs"]["a"]["rule"] = "corrupt"
        first["proofs"]["b"]["premises"].clear()
        self.assertEqual(deduce(facts, rules), expected)


class ValidationTest(unittest.TestCase):
    def assert_error(self, code, path, rule_id=None, fact=None):
        return _ErrorContext(self, code, path, rule_id, fact)

    def test_fact_container_and_item_validation(self):
        with self.assert_error("invalid_facts", "facts"):
            deduce(None, [])
        with self.assert_error("invalid_facts", "facts"):
            deduce(("a",), [])
        with self.assert_error("invalid_fact", "facts[0]", fact=""):
            deduce([""], [])
        with self.assert_error("invalid_fact", "facts[1]", fact=7):
            deduce(["a", 7], [])
        with self.assert_error("duplicate_fact", "facts[1]", fact="a"):
            deduce(["a", "a"], [])

    def test_rules_container_and_rule_shape_validation(self):
        with self.assert_error("invalid_rules", "rules"):
            deduce([], {})

        bad_rules = [
            None,
            [],
            {},
            {"id": "r", "head": "a"},
            {"id": "r", "body": []},
            {"id": "r", "head": "a", "body": [], "extra": True},
            {"id": "r", "head": "a", "body": [], 7: "non-string key"},
        ]
        for bad_rule in bad_rules:
            with self.subTest(rule=bad_rule):
                raw_id = bad_rule.get("id") if isinstance(bad_rule, dict) else None
                with self.assert_error("invalid_rule", "rules[0]", rule_id=raw_id):
                    deduce([], [bad_rule])

    def test_rule_id_and_head_validation(self):
        for bad_id in ["", None, 9]:
            with self.subTest(rule_id=bad_id):
                with self.assert_error(
                    "invalid_rule_id", "rules[0].id", rule_id=bad_id
                ):
                    deduce([], [rule(bad_id, "a", [])])

        for bad_head in ["", None, False]:
            with self.subTest(head=bad_head):
                with self.assert_error(
                    "invalid_head",
                    "rules[0].head",
                    rule_id="r",
                    fact=bad_head,
                ):
                    deduce([], [rule("r", bad_head, [])])

    def test_body_container_and_item_validation(self):
        for bad_body in [None, "a", {}, ("a",)]:
            with self.subTest(body=bad_body):
                with self.assert_error(
                    "invalid_body", "rules[0].body", rule_id="r"
                ):
                    deduce([], [rule("r", "a", bad_body)])

        bad_bodies = [
            (["a", ""], 1, ""),
            ([None], 0, None),
            (["a", 3], 1, 3),
            ([False], 0, False),
        ]
        for body, index, bad_fact in bad_bodies:
            with self.subTest(body=body):
                with self.assert_error(
                    "invalid_body_fact",
                    f"rules[0].body[{index}]",
                    rule_id="r",
                    fact=bad_fact,
                ):
                    deduce([], [rule("r", "a", body)])

        with self.assert_error(
            "duplicate_body_fact",
            "rules[0].body[2]",
            rule_id="r",
            fact="a",
        ):
            deduce([], [rule("r", "d", ["a", "b", "a"])])

    def test_duplicate_rule_id_validation(self):
        rules = [
            rule("dup", "a", []),
            rule("dup", "b", ["a"]),
        ]
        with self.assert_error(
            "duplicate_rule_id", "rules[1].id", rule_id="dup"
        ):
            deduce([], rules)

    def test_validation_precedence(self):
        with self.assert_error("invalid_fact", "facts[0]", fact=""):
            deduce([""], None)

        first_bad = rule("", "", None)
        second_bad = rule("ok", "", None)
        with self.assert_error("invalid_rule_id", "rules[0].id", rule_id=""):
            deduce([], [first_bad, second_bad])

        with self.assert_error(
            "invalid_head", "rules[0].head", rule_id="r", fact=""
        ):
            deduce([], [rule("r", "", None)])

        with self.assert_error("invalid_body", "rules[0].body", rule_id="r"):
            deduce([], [rule("r", "a", None)])

        duplicate = rule("dup", "", [])
        with self.assert_error(
            "invalid_head",
            "rules[1].head",
            rule_id="dup",
            fact="",
        ):
            deduce([], [rule("dup", "a", []), duplicate])

        duplicate = rule("dup", "b", ["a", 4])
        with self.assert_error(
            "invalid_body_fact",
            "rules[1].body[1]",
            rule_id="dup",
            fact=4,
        ):
            deduce([], [rule("dup", "a", []), duplicate])

    def test_error_is_value_error_and_constructor_attributes(self):
        error = HornError("code", "path", "rule", "fact")
        self.assertIsInstance(error, ValueError)
        self.assertEqual(
            (error.code, error.path, error.rule_id, error.fact),
            ("code", "path", "rule", "fact"),
        )


class _ErrorContext:
    def __init__(self, test, code, path, rule_id, fact):
        self.test = test
        self.expected = (code, path, rule_id, fact)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            raise AssertionError(
                f"expected HornError {self.expected[0]}, nothing raised"
            )
        if not issubclass(exc_type, HornError):
            return False
        actual = (exc.code, exc.path, exc.rule_id, exc.fact)
        self.test.assertEqual(actual, self.expected)
        return True


if __name__ == "__main__":
    unittest.main()
