import copy
import itertools
import operator
import random
import unittest

import csp


OPERATORS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def make_problem(variables=None, constraints=None):
    if variables is None:
        variables = {"A": [1], "B": [1, 2]}
    if constraints is None:
        constraints = []
    return {"variables": variables, "constraints": constraints}


def compare_constraint(left, op, right, delta=0):
    return {
        "kind": "compare",
        "left": left,
        "op": op,
        "right": right,
        "delta": delta,
    }


def sum_constraint(terms, op, target):
    return {
        "kind": "sum",
        "terms": [{"var": name, "coef": coef} for name, coef in terms],
        "op": op,
        "target": target,
    }


def condition(name, op, value):
    return {"var": name, "op": op, "value": value}


def holds_condition(condition_value, assignment):
    return OPERATORS[condition_value["op"]](
        assignment[condition_value["var"]], condition_value["value"]
    )


def constraint_holds(constraint, assignment):
    kind = constraint["kind"]
    if kind == "compare":
        return OPERATORS[constraint["op"]](
            assignment[constraint["left"]],
            assignment[constraint["right"]] + constraint.get("delta", 0),
        )
    if kind == "all_different":
        values = [assignment[name] for name in constraint["vars"]]
        return len(values) == len(set(values))
    if kind == "sum":
        total = sum(
            term["coef"] * assignment[term["var"]]
            for term in constraint["terms"]
        )
        return OPERATORS[constraint["op"]](total, constraint["target"])
    if kind == "imply":
        return not holds_condition(
            constraint["if"], assignment
        ) or holds_condition(constraint["then"], assignment)
    raise AssertionError("unknown constraint in brute oracle")


def brute_force(problem):
    names = sorted(problem["variables"])
    domains = [sorted(problem["variables"][name]) for name in names]
    for values in itertools.product(*domains):
        assignment = dict(zip(names, values))
        if all(
            constraint_holds(constraint, assignment)
            for constraint in problem["constraints"]
        ):
            return assignment
    return None


class ConstraintSatisfactionTest(unittest.TestCase):
    def assert_error(self, problem, code, path, detail):
        with self.assertRaises(csp.CspError) as caught:
            csp.solve(problem)
        self.assertIsInstance(caught.exception, ValueError)
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(caught.exception.path, path)
        self.assertEqual(caught.exception.detail, detail)

    def test_documented_example_and_sorted_plain_int_result(self):
        problem = {
            "variables": {
                "C": [1, 2, 3],
                "A": [3, 1, 2],
                "B": [1, 2, 3],
            },
            "constraints": [
                {"kind": "all_different", "vars": ["A", "B"]},
                compare_constraint("A", "<", "B"),
                sum_constraint(
                    [("A", 1), ("B", 1), ("C", 1)], "==", 6
                ),
            ],
        }
        original = copy.deepcopy(problem)
        result = csp.solve(problem)
        self.assertEqual(result, {"A": 1, "B": 2, "C": 3})
        self.assertEqual(list(result), ["A", "B", "C"])
        self.assertTrue(all(type(value) is int for value in result.values()))
        self.assertEqual(problem, original)

    def test_lexicographic_tie_break_uses_sorted_names_not_input_order(self):
        problem = make_problem(
            {"z": [9, 8], "a": [2, 1], "m": [5, 4]},
            [compare_constraint("a", "!=", "m")],
        )
        self.assertEqual(
            csp.solve(problem), {"a": 1, "m": 4, "z": 8}
        )
        result = csp.solve(problem)
        self.assertEqual(list(result), ["a", "m", "z"])
        result["a"] = 99
        self.assertEqual(csp.solve(problem)["a"], 1)

    def test_backtracking_undoes_a_failed_first_branch(self):
        problem = make_problem(
            {"a": [0, 1], "b": [0, 1], "c": [0, 1]},
            [
                compare_constraint("b", "!=", "c"),
                sum_constraint(
                    [("a", 1), ("b", 1), ("c", 1)], "==", 2
                ),
            ],
        )
        self.assertEqual(csp.solve(problem), {"a": 1, "b": 0, "c": 1})

    def test_all_different_matching_prunes_a_hall_subset_to_unsat(self):
        impossible = make_problem(
            {
                "a": [1, 2],
                "b": [1, 2],
                "c": [1, 2, 3],
                "d": [3],
            },
            [{"kind": "all_different", "vars": ["a", "b", "c", "d"]}],
        )
        self.assertIsNone(csp.solve(impossible))

        possible = make_problem(
            {
                "a": [1, 2, 3],
                "b": [1, 2, 3],
                "c": [1, 2, 3],
                "d": [4],
            },
            [{"kind": "all_different", "vars": ["a", "b", "c", "d"]}],
        )
        self.assertEqual(
            csp.solve(possible), {"a": 1, "b": 2, "c": 3, "d": 4}
        )

    def test_weighted_negative_coefficients_and_inequality(self):
        problem = make_problem(
            {"a": [1, 2, 3], "b": [1, 2], "c": [-2, -1]},
            [
                sum_constraint(
                    [("a", 2), ("b", -1), ("c", 3)], ">=", 0
                )
            ],
        )
        self.assertEqual(csp.solve(problem), {"a": 2, "b": 1, "c": -1})

    def test_all_sum_operators_have_exact_semantics(self):
        expected = {
            "==": 2,
            "!=": 0,
            "<": 0,
            "<=": 0,
            ">": 3,
            ">=": 2,
        }
        for op, value in expected.items():
            with self.subTest(op=op):
                problem = make_problem(
                    {"x": [0, 1, 2, 3]},
                    [sum_constraint([("x", 1)], op, 2)],
                )
                self.assertEqual(csp.solve(problem), {"x": value})

    def test_implication_truth_contrapositive_and_same_variable(self):
        direct = make_problem(
            {"a": [1, 2], "b": [1, 2]},
            [{
                "kind": "imply",
                "if": condition("a", "==", 1),
                "then": condition("b", "!=", 2),
            }],
        )
        self.assertEqual(csp.solve(direct), {"a": 1, "b": 1})

        forced_antecedent_false = make_problem(
            {"a": [1, 2], "b": [2]},
            [{
                "kind": "imply",
                "if": condition("a", "==", 1),
                "then": condition("b", "!=", 2),
            }],
        )
        self.assertEqual(
            csp.solve(forced_antecedent_false), {"a": 2, "b": 2}
        )

        same_variable = make_problem(
            {"x": [2, 3]},
            [{
                "kind": "imply",
                "if": condition("x", ">=", 2),
                "then": condition("x", "!=", 3),
            }],
        )
        self.assertEqual(csp.solve(same_variable), {"x": 2})

    def test_unsat_is_none_and_same_variable_compare_uses_one_value(self):
        self.assertIsNone(
            csp.solve(make_problem({"x": [1, 2]}, [compare_constraint("x", "!=", "x")]))
        )
        self.assertEqual(
            csp.solve(make_problem({"x": [1, 2]}, [compare_constraint("x", "<", "x", 1)])),
            {"x": 1},
        )

    def test_eight_queens_search_and_exact_lexicographic_minimum(self):
        names = [f"q{index}" for index in range(8)]
        constraints = [{"kind": "all_different", "vars": names}]
        for i in range(8):
            for j in range(i + 1, 8):
                distance = j - i
                constraints.append(
                    compare_constraint(
                        f"q{i}", "!=", f"q{j}", distance
                    )
                )
                constraints.append(
                    compare_constraint(
                        f"q{i}", "!=", f"q{j}", -distance
                    )
                )
        problem = make_problem(
            {name: list(range(1, 9)) for name in names}, constraints
        )
        result = csp.solve(problem)
        self.assertEqual(
            result,
            {
                "q0": 1,
                "q1": 5,
                "q2": 8,
                "q3": 6,
                "q4": 3,
                "q5": 7,
                "q6": 2,
                "q7": 4,
            },
        )
        values = [result[name] for name in names]
        self.assertEqual(len(set(values)), 8)
        for i in range(8):
            for j in range(i + 1, 8):
                self.assertNotEqual(abs(values[i] - values[j]), j - i)

    def test_root_variables_and_domain_validation(self):
        self.assert_error([], "invalid_type", "$", "object")
        self.assert_error(
            {"variables": {}}, "missing_key", "constraints", "constraints"
        )
        self.assert_error(
            {"variables": {"A": [1]}, "constraints": [], "extra": 1},
            "unknown_key",
            "extra",
            "extra",
        )
        self.assert_error(
            make_problem(variables=[]),
            "invalid_type",
            "variables",
            "object",
        )
        self.assert_error(
            make_problem(variables={}), "invalid_value", "variables", "empty"
        )
        self.assert_error(
            make_problem(variables={"1A": [1]}),
            "invalid_value",
            "variables",
            "identifier",
        )
        self.assert_error(
            make_problem(variables={"A": []}),
            "invalid_value",
            "variables.A",
            "empty",
        )
        self.assert_error(
            make_problem(variables={"A": [1, True]}),
            "invalid_type",
            "variables.A[1]",
            "integer",
        )
        self.assert_error(
            make_problem(variables={"A": [1, 1]}),
            "invalid_value",
            "variables.A[1]",
            "duplicate",
        )
        self.assert_error(
            make_problem(constraints={}),
            "invalid_type",
            "constraints",
            "array",
        )

    def test_constraint_structure_and_reference_validation(self):
        self.assert_error(
            make_problem(constraints=[{}]),
            "missing_key",
            "constraints[0].kind",
            "kind",
        )
        self.assert_error(
            make_problem(constraints=[{"kind": "xor"}]),
            "invalid_value",
            "constraints[0].kind",
            "constraint_kind",
        )
        self.assert_error(
            make_problem(constraints=[{"kind": "compare", "left": "A", "op": "=="}]),
            "missing_key",
            "constraints[0].right",
            "right",
        )
        self.assert_error(
            make_problem(constraints=[compare_constraint("Z", "==", "B")]),
            "unknown_variable",
            "constraints[0].left",
            "Z",
        )
        self.assert_error(
            make_problem(constraints=[compare_constraint("A", "~", "B")]),
            "invalid_value",
            "constraints[0].op",
            "operator",
        )
        self.assert_error(
            make_problem(
                constraints=[compare_constraint("A", "==", "B", True)]
            ),
            "invalid_type",
            "constraints[0].delta",
            "integer",
        )
        self.assert_error(
            make_problem(constraints=[{"kind": "compare", "left": 3, "op": "==", "right": "B"}]),
            "invalid_type",
            "constraints[0].left",
            "string",
        )

    def test_all_different_and_sum_validation(self):
        self.assert_error(
            make_problem(
                constraints=[{"kind": "all_different", "vars": ["A"]}]
            ),
            "invalid_value",
            "constraints[0].vars",
            "at_least_two",
        )
        self.assert_error(
            make_problem(
                constraints=[{"kind": "all_different", "vars": ["A", "A"]}]
            ),
            "invalid_value",
            "constraints[0].vars[1]",
            "duplicate",
        )
        self.assert_error(
            make_problem(
                constraints=[sum_constraint([], "==", 0)]
            ),
            "invalid_value",
            "constraints[0].terms",
            "empty",
        )
        self.assert_error(
            make_problem(
                constraints=[sum_constraint([("A", 0)], "==", 0)]
            ),
            "invalid_value",
            "constraints[0].terms[0].coef",
            "nonzero",
        )
        self.assert_error(
            make_problem(
                constraints=[
                    sum_constraint([("A", 1), ("A", 2)], "==", 0)
                ]
            ),
            "invalid_value",
            "constraints[0].terms[1].var",
            "duplicate",
        )
        bad_target = sum_constraint([("A", 1)], "==", 0)
        bad_target["target"] = 1.5
        self.assert_error(
            make_problem(constraints=[bad_target]),
            "invalid_type",
            "constraints[0].target",
            "integer",
        )

    def test_implication_validation_and_unknown_key_precedence(self):
        self.assert_error(
            make_problem(
                constraints=[{
                    "kind": "imply",
                    "if": condition("A", "==", 1),
                }]
            ),
            "missing_key",
            "constraints[0].then",
            "then",
        )
        self.assert_error(
            make_problem(
                constraints=[{
                    "kind": "imply",
                    "if": condition("Z", "==", 1),
                    "then": condition("B", "==", 2),
                }]
            ),
            "unknown_variable",
            "constraints[0].if.var",
            "Z",
        )
        extra_condition = condition("A", "==", 1)
        extra_condition["extra"] = 7
        self.assert_error(
            make_problem(
                constraints=[{
                    "kind": "imply",
                    "if": extra_condition,
                    "then": condition("B", "==", 2),
                }]
            ),
            "unknown_key",
            "constraints[0].if.extra",
            "extra",
        )
        self.assert_error(
            {"zzz": 1, "aaa": 2},
            "unknown_key",
            "aaa",
            "aaa",
        )
        self.assert_error(
            make_problem(
                constraints=[{"kind": "compare", "zzz": 1}]
            ),
            "unknown_key",
            "constraints[0].zzz",
            "zzz",
        )

    def test_seeded_small_problems_match_independent_brute_force(self):
        rng = random.Random(20261223)
        names = ["A", "B", "C"]
        operators = ["==", "!=", "<", "<=", ">", ">="]

        for case_index in range(60):
            variables = {
                name: rng.sample(range(4), rng.randint(1, 3))
                for name in names
            }
            constraints = []
            for _ in range(rng.randint(0, 4)):
                kind = rng.choice(["compare", "all_different", "sum", "imply"])
                if kind == "compare":
                    constraints.append(
                        compare_constraint(
                            rng.choice(names),
                            rng.choice(operators),
                            rng.choice(names),
                            rng.randint(-1, 1),
                        )
                    )
                elif kind == "all_different":
                    selected = rng.sample(names, rng.choice([2, 3]))
                    constraints.append(
                        {"kind": "all_different", "vars": selected}
                    )
                elif kind == "sum":
                    selected = rng.sample(
                        names, rng.randint(1, len(names))
                    )
                    constraints.append(
                        sum_constraint(
                            [
                                (name, rng.choice([-2, -1, 1, 2]))
                                for name in selected
                            ],
                            rng.choice(operators),
                            rng.randint(-2, 5),
                        )
                    )
                else:
                    constraints.append({
                        "kind": "imply",
                        "if": condition(
                            rng.choice(names),
                            rng.choice(operators),
                            rng.randint(0, 3),
                        ),
                        "then": condition(
                            rng.choice(names),
                            rng.choice(operators),
                            rng.randint(0, 3),
                        ),
                    })

            problem = make_problem(variables, constraints)
            snapshot = copy.deepcopy(problem)
            expected = brute_force(problem)
            with self.subTest(case=case_index):
                actual = csp.solve(problem)
                self.assertEqual(actual, expected)
                self.assertEqual(problem, snapshot)
                if actual is not None:
                    self.assertEqual(list(actual), sorted(names))


if __name__ == "__main__":
    unittest.main()
