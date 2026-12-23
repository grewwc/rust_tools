"""Deterministic finite-domain constraint satisfaction solver."""

import operator
import re


_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_OPERATOR_FUNCTIONS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}
_CONSTRAINT_KINDS = frozenset({"compare", "all_different", "sum", "imply"})


class CspError(ValueError):
    """A problem specification is malformed."""

    def __init__(self, code, path, detail=None):
        super().__init__(f"{code} at {path}: {detail}")
        self.code = code
        self.path = path
        self.detail = detail


def _child(path, key):
    return f"{path}.{key}" if path else key


def _element(path, index):
    return f"{path}[{index}]"


def _fail(code, path, detail=None):
    raise CspError(code, path, detail)


def _require_object(value, path):
    if not isinstance(value, dict):
        _fail("invalid_type", path or "$", "object")
    for key in value:
        if not isinstance(key, str):
            _fail("invalid_type", path or "$", "string_key")


def _require_array(value, path):
    if not isinstance(value, list):
        _fail("invalid_type", path, "array")


def _require_integer(value, path):
    if isinstance(value, bool) or not isinstance(value, int):
        _fail("invalid_type", path, "integer")
    return int(value)


def _check_keys(value, path, allowed, required):
    for key in sorted(value):
        if key not in allowed:
            _fail("unknown_key", _child(path, key), key)
    for key in required:
        if key not in value:
            _fail("missing_key", _child(path, key), key)


def _parse_operator(value, path):
    if not isinstance(value, str):
        _fail("invalid_type", path, "string")
    if value not in _OPERATOR_FUNCTIONS:
        _fail("invalid_value", path, "operator")
    return value


def _parse_variable(value, path, variable_names):
    if not isinstance(value, str):
        _fail("invalid_type", path, "string")
    if value not in variable_names:
        _fail("unknown_variable", path, value)
    return value


def _parse_condition(value, path, variable_names):
    _require_object(value, path)
    allowed = {"var", "op", "value"}
    _check_keys(value, path, allowed, ("var", "op", "value"))
    name = _parse_variable(value["var"], _child(path, "var"), variable_names)
    op = _parse_operator(value["op"], _child(path, "op"))
    operand = _require_integer(value["value"], _child(path, "value"))
    return name, op, operand


def _parse_problem(problem):
    _require_object(problem, "")
    _check_keys(
        problem,
        "",
        {"variables", "constraints"},
        ("variables", "constraints"),
    )

    raw_domains = problem["variables"]
    _require_object(raw_domains, "variables")
    if not raw_domains:
        _fail("invalid_value", "variables", "empty")

    domains = {}
    for name, raw_values in raw_domains.items():
        if _NAME_RE.fullmatch(name) is None:
            _fail("invalid_value", "variables", "identifier")
        path = _child("variables", name)
        _require_array(raw_values, path)
        if not raw_values:
            _fail("invalid_value", path, "empty")
        values = []
        seen = set()
        for index, raw_value in enumerate(raw_values):
            value_path = _element(path, index)
            value = _require_integer(raw_value, value_path)
            if value in seen:
                _fail("invalid_value", value_path, "duplicate")
            seen.add(value)
            values.append(value)
        domains[name] = tuple(sorted(values))

    variable_names = frozenset(domains)
    raw_constraints = problem["constraints"]
    _require_array(raw_constraints, "constraints")
    constraints = []

    for index, constraint in enumerate(raw_constraints):
        path = _element("constraints", index)
        _require_object(constraint, path)
        if "kind" not in constraint:
            _fail("missing_key", _child(path, "kind"), "kind")
        kind = constraint["kind"]
        if not isinstance(kind, str):
            _fail("invalid_type", _child(path, "kind"), "string")
        if kind not in _CONSTRAINT_KINDS:
            _fail("invalid_value", _child(path, "kind"), "constraint_kind")

        if kind == "compare":
            allowed = {"kind", "left", "op", "right", "delta"}
            required = ("kind", "left", "op", "right")
            _check_keys(constraint, path, allowed, required)
            left = _parse_variable(
                constraint["left"], _child(path, "left"), variable_names
            )
            op = _parse_operator(constraint["op"], _child(path, "op"))
            right = _parse_variable(
                constraint["right"], _child(path, "right"), variable_names
            )
            delta = _require_integer(
                constraint.get("delta", 0), _child(path, "delta")
            )
            constraints.append((kind, left, op, right, delta))

        elif kind == "all_different":
            _check_keys(
                constraint, path, {"kind", "vars"}, ("kind", "vars")
            )
            raw_names = constraint["vars"]
            names_path = _child(path, "vars")
            _require_array(raw_names, names_path)
            if len(raw_names) < 2:
                _fail("invalid_value", names_path, "at_least_two")
            names = []
            seen = set()
            for name_index, raw_name in enumerate(raw_names):
                name_path = _element(names_path, name_index)
                name = _parse_variable(raw_name, name_path, variable_names)
                if name in seen:
                    _fail("invalid_value", name_path, "duplicate")
                seen.add(name)
                names.append(name)
            constraints.append((kind, tuple(names)))

        elif kind == "sum":
            allowed = {"kind", "terms", "op", "target"}
            required = ("kind", "terms", "op", "target")
            _check_keys(constraint, path, allowed, required)
            raw_terms = constraint["terms"]
            terms_path = _child(path, "terms")
            _require_array(raw_terms, terms_path)
            if not raw_terms:
                _fail("invalid_value", terms_path, "empty")
            terms = []
            seen = set()
            for term_index, raw_term in enumerate(raw_terms):
                term_path = _element(terms_path, term_index)
                _require_object(raw_term, term_path)
                _check_keys(
                    raw_term,
                    term_path,
                    {"var", "coef"},
                    ("var", "coef"),
                )
                name = _parse_variable(
                    raw_term["var"], _child(term_path, "var"), variable_names
                )
                if name in seen:
                    _fail(
                        "invalid_value",
                        _child(term_path, "var"),
                        "duplicate",
                    )
                seen.add(name)
                coefficient = _require_integer(
                    raw_term["coef"], _child(term_path, "coef")
                )
                if coefficient == 0:
                    _fail(
                        "invalid_value",
                        _child(term_path, "coef"),
                        "nonzero",
                    )
                terms.append((name, coefficient))
            op = _parse_operator(constraint["op"], _child(path, "op"))
            target = _require_integer(
                constraint["target"], _child(path, "target")
            )
            constraints.append((kind, tuple(terms), op, target))

        else:
            _check_keys(
                constraint, path, {"kind", "if", "then"}, ("kind", "if", "then")
            )
            antecedent = _parse_condition(
                constraint["if"], _child(path, "if"), variable_names
            )
            consequent = _parse_condition(
                constraint["then"], _child(path, "then"), variable_names
            )
            constraints.append((kind, antecedent, consequent))

    return sorted(domains), domains, tuple(constraints)


def _compare(left, op, right):
    return _OPERATOR_FUNCTIONS[op](left, right)


def _range_can_satisfy(op, minimum, maximum, target):
    """Return whether an op can hold for some value in this exact range.

    The range comes from independently selected term extrema. For inequalities
    its endpoints are sufficient for sound pruning even when intermediate sums
    have holes.
    """
    if op == "==":
        return minimum <= target <= maximum
    if op == "!=":
        return minimum != target or maximum != target
    if op == "<":
        return minimum < target
    if op == "<=":
        return minimum <= target
    if op == ">":
        return maximum > target
    return maximum >= target


def _term_bounds(name, coefficient, domains):
    values = domains[name]
    if coefficient > 0:
        return coefficient * values[0], coefficient * values[-1]
    return coefficient * values[-1], coefficient * values[0]


def _propagate_compare(constraint, domains):
    _, left, op, right, delta = constraint
    left_values = domains[left]
    right_values = domains[right]

    if left == right:
        kept = tuple(
            value
            for value in left_values
            if _compare(value, op, value + delta)
        )
        if not kept:
            return None
        changed = kept != left_values
        domains[left] = kept
        return changed

    kept_left = tuple(
        left_value
        for left_value in left_values
        if any(
            _compare(left_value, op, right_value + delta)
            for right_value in right_values
        )
    )
    if not kept_left:
        return None
    kept_right = tuple(
        right_value
        for right_value in right_values
        if any(
            _compare(left_value, op, right_value + delta)
            for left_value in left_values
        )
    )
    if not kept_right:
        return None

    changed = kept_left != left_values or kept_right != right_values
    domains[left] = kept_left
    domains[right] = kept_right
    return changed


def _matching_exists(domain_lists):
    """Check whether distinct representatives exist for all variable lists."""
    value_owner = {}

    def augment(index, visited_values):
        for value in domain_lists[index]:
            if value in visited_values:
                continue
            visited_values.add(value)
            owner = value_owner.get(value)
            if owner is None or augment(owner, visited_values):
                value_owner[value] = index
                return True
        return False

    order = sorted(range(len(domain_lists)), key=lambda i: len(domain_lists[i]))
    return all(augment(index, set()) for index in order)


def _forced_matching_exists(index, value, domain_lists):
    remaining = []
    for other_index, values in enumerate(domain_lists):
        if other_index == index:
            continue
        filtered = tuple(item for item in values if item != value)
        if not filtered:
            return False
        remaining.append(filtered)
    return _matching_exists(remaining)


def _propagate_all_different(constraint, domains):
    names = constraint[1]
    domain_lists = [domains[name] for name in names]
    if not _matching_exists(domain_lists):
        return None

    changed = False
    for index, name in enumerate(names):
        original = domain_lists[index]
        kept = tuple(
            value
            for value in original
            if _forced_matching_exists(index, value, domain_lists)
        )
        if not kept:
            return None
        if kept != original:
            changed = True
        domain_lists[index] = kept
        domains[name] = kept
    return changed


def _propagate_sum(constraint, domains):
    _, terms, op, target = constraint
    changed = False

    for index, (name, coefficient) in enumerate(terms):
        other_min = 0
        other_max = 0
        for other_index, (other_name, other_coefficient) in enumerate(terms):
            if index == other_index:
                continue
            minimum, maximum = _term_bounds(
                other_name, other_coefficient, domains
            )
            other_min += minimum
            other_max += maximum

        kept = []
        for value in domains[name]:
            centered = coefficient * value
            if _range_can_satisfy(
                op,
                other_min + centered,
                other_max + centered,
                target,
            ):
                kept.append(value)
        if not kept:
            return None
        kept = tuple(kept)
        if kept != domains[name]:
            changed = True
        domains[name] = kept
    return changed


def _condition_holds(condition, value):
    _, op, operand = condition
    return _compare(value, op, operand)


def _propagate_imply(constraint, domains):
    _, antecedent, consequent = constraint
    left = antecedent[0]
    right = consequent[0]
    left_values = domains[left]
    right_values = domains[right]

    if left == right:
        kept = tuple(
            value
            for value in left_values
            if not _condition_holds(antecedent, value)
            or _condition_holds(consequent, value)
        )
        if not kept:
            return None
        changed = kept != left_values
        domains[left] = kept
        return changed

    right_has_consequent = any(
        _condition_holds(consequent, value) for value in right_values
    )
    kept_left = left_values
    if not right_has_consequent:
        kept_left = tuple(
            value
            for value in left_values
            if not _condition_holds(antecedent, value)
        )
        if not kept_left:
            return None

    left_has_non_antecedent = any(
        not _condition_holds(antecedent, value) for value in left_values
    )
    kept_right = right_values
    if not left_has_non_antecedent:
        kept_right = tuple(
            value
            for value in right_values
            if _condition_holds(consequent, value)
        )
        if not kept_right:
            return None

    changed = kept_left != left_values or kept_right != right_values
    domains[left] = kept_left
    domains[right] = kept_right
    return changed


_PROPAGATORS = {
    "compare": _propagate_compare,
    "all_different": _propagate_all_different,
    "sum": _propagate_sum,
    "imply": _propagate_imply,
}


def _propagate(constraints, domains):
    while True:
        changed = False
        for constraint in constraints:
            result = _PROPAGATORS[constraint[0]](constraint, domains)
            if result is None:
                return None
            changed = changed or result
        if not changed:
            return domains


def _constraints_hold(assignment, constraints):
    for constraint in constraints:
        kind = constraint[0]
        if kind == "compare":
            _, left, op, right, delta = constraint
            if not _compare(
                assignment[left], op, assignment[right] + delta
            ):
                return False
        elif kind == "all_different":
            if len({assignment[name] for name in constraint[1]}) != len(
                constraint[1]
            ):
                return False
        elif kind == "sum":
            total = sum(
                coefficient * assignment[name]
                for name, coefficient in constraint[1]
            )
            if not _compare(total, constraint[2], constraint[3]):
                return False
        else:
            antecedent, consequent = constraint[1], constraint[2]
            if _condition_holds(
                antecedent, assignment[antecedent[0]]
            ) and not _condition_holds(
                consequent, assignment[consequent[0]]
            ):
                return False
    return True


def _search(names, constraints, domains):
    domains = _propagate(constraints, domains)
    if domains is None:
        return None

    branch_name = next(
        (name for name in names if len(domains[name]) > 1), None
    )
    if branch_name is None:
        assignment = {name: domains[name][0] for name in names}
        if _constraints_hold(assignment, constraints):
            return assignment
        return None

    for value in domains[branch_name]:
        child = dict(domains)
        child[branch_name] = (value,)
        answer = _search(names, constraints, child)
        if answer is not None:
            return answer
    return None


def solve(problem):
    """Return the lexicographically smallest solution, or None if unsat."""
    names, domains, constraints = _parse_problem(problem)
    return _search(names, constraints, domains)
