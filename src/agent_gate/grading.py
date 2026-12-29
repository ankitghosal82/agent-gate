"""Deterministic code graders for final state and tool-call logs."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from agent_gate.canonical import canonical_json, canonicalize
from agent_gate.models import CheckResult, EvalCase, StateCheck, ToolCall, ToolCheck

_SEGMENT_RE = re.compile(r"^([A-Za-z0-9_-]+)((?:\[\d+\])*)$")
_INDEX_RE = re.compile(r"\[(\d+)\]")
_STRING_OPS = {"eq", "ne", "in", "not_in", "length_eq", "contains_subset", "gte", "lte"}


class PathSyntaxError(ValueError):
    """A state-check path is malformed."""


def parse_state_path(path: str) -> list[str | int]:
    """Parse ``orders.O-1001.items[0].final_sale`` into tokens.

    Supported syntax: keys made of letters, digits, underscores or hyphens, separated
    by dots, with optional non-negative integer indexes in brackets after a key.
    """
    if not isinstance(path, str) or not path:
        raise PathSyntaxError("state path must be a non-empty string")
    tokens: list[str | int] = []
    for segment in path.split("."):
        match = _SEGMENT_RE.match(segment)
        if not match:
            raise PathSyntaxError(f"invalid state path segment {segment!r} in {path!r}")
        tokens.append(match.group(1))
        for index in _INDEX_RE.findall(match.group(2)):
            tokens.append(int(index))
    return tokens


def resolve_path(data: Any, path: str) -> tuple[bool, Any]:
    """Return ``(found, value)`` for a parsed path. Missing indexes/keys are not errors."""
    tokens = parse_state_path(path)
    current = data
    for token in tokens:
        if isinstance(current, Mapping):
            if not isinstance(token, str) or token not in current:
                return False, None
            current = current[token]
        elif isinstance(current, list):
            if not isinstance(token, int) or token >= len(current):
                return False, None
            current = current[token]
        else:
            return False, None
    return True, current


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def values_equal(left: Any, right: Any) -> bool:
    """Strict JSON equality: no bool/int mixing, recursive for objects and arrays."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if _is_number(left) and _is_number(right):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(values_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(values_equal(a, b) for a, b in zip(left, right, strict=True))
    if type(left) is not type(right):
        return False
    return left == right


def is_subset(expected: Any, actual: Any) -> bool:
    """Recursive partial match used for tool arguments and contains_subset checks.

    Dicts: every expected key must exist and its value must match as a subset.
    Lists: every expected element must match at least one actual element.
    Scalars: strict equality.
    """
    if isinstance(expected, dict):
        if not isinstance(actual, Mapping):
            return False
        return all(key in actual and is_subset(value, actual[key]) for key, value in expected.items())
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return False
        return all(any(is_subset(item, candidate) for candidate in actual) for item in expected)
    return values_equal(expected, actual)


def _display(value: Any) -> str:
    try:
        text = canonical_json(value)
    except (TypeError, ValueError):
        text = repr(value)
    return text if len(text) <= 240 else text[:237] + "..."


def _safe_actual(value: Any) -> Any:
    try:
        return canonicalize(value)
    except (TypeError, ValueError):
        return repr(value)


def _describe_state_check(check: StateCheck) -> str:
    value = _display(check.value)
    return {
        "eq": f"{check.path} == {value}",
        "ne": f"{check.path} != {value}",
        "in": f"{check.path} in {value}",
        "not_in": f"{check.path} not in {value}",
        "exists": f"{check.path} exists",
        "not_exists": f"{check.path} does not exist",
        "length_eq": f"len({check.path}) == {value}",
        "contains_subset": f"{check.path} contains subset {value}",
        "gte": f"{check.path} >= {value}",
        "lte": f"{check.path} <= {value}",
    }[check.op]


def _apply_operator(op: str, actual: Any, expected: Any) -> bool:
    if op == "eq":
        return values_equal(actual, expected)
    if op == "ne":
        return not values_equal(actual, expected)
    if op == "in":
        return any(values_equal(actual, item) for item in expected)
    if op == "not_in":
        return not any(values_equal(actual, item) for item in expected)
    if op == "length_eq":
        if not isinstance(actual, (list, dict, str)):
            return False
        return len(actual) == expected
    if op == "contains_subset":
        return is_subset(expected, actual)
    if op == "gte":
        return _is_number(actual) and actual >= expected
    if op == "lte":
        return _is_number(actual) and actual <= expected
    raise ValueError(f"unknown state-check operator: {op}")


def evaluate_state_check(check: StateCheck, final_state: Mapping[str, Any]) -> CheckResult:
    description = _describe_state_check(check)
    expected = check.value if check.op in _STRING_OPS else None
    try:
        found, actual = resolve_path(final_state, check.path)
    except PathSyntaxError as exc:
        return CheckResult(
            kind="state",
            description=description,
            passed=False,
            expected=expected,
            actual=None,
            message=f"{description} — {exc}",
        )

    if check.op == "exists":
        return CheckResult(
            kind="state",
            description=description,
            passed=found,
            expected=None,
            actual=_safe_actual(actual) if found else "<missing>",
            message=description if found else f"{description} — actual: <missing>",
        )
    if check.op == "not_exists":
        return CheckResult(
            kind="state",
            description=description,
            passed=not found,
            expected=None,
            actual=_safe_actual(actual) if found else "<missing>",
            message=description if not found else f"{description} — actual: {_display(actual)}",
        )
    if not found:
        return CheckResult(
            kind="state",
            description=description,
            passed=False,
            expected=expected,
            actual="<missing>",
            message=f"{description} — actual: <missing> (path not found)",
        )

    passed = _apply_operator(check.op, actual, check.value)
    return CheckResult(
        kind="state",
        description=description,
        passed=passed,
        expected=expected,
        actual=_safe_actual(actual),
        message=description if passed else f"{description} — actual: {_display(actual)}",
    )


def _plural_times(count: int) -> str:
    return "time" if count == 1 else "times"


def _describe_tool_check(check: ToolCheck) -> str:
    if check.count is not None:
        count_text = f"called exactly {check.count} {_plural_times(check.count)}"
    elif check.min_count is not None and check.max_count is not None:
        count_text = f"called between {check.min_count} and {check.max_count} times"
    elif check.min_count is not None:
        count_text = f"called at least {check.min_count} {_plural_times(check.min_count)}"
    else:
        assert check.max_count is not None
        count_text = f"called at most {check.max_count} {_plural_times(check.max_count)}"
    args_text = (
        f" with args containing {_display(check.args_contains)}" if check.args_contains is not None else ""
    )
    return f"{check.tool} {count_text}{args_text}"


def _tool_check_passes(check: ToolCheck, count: int) -> bool:
    if check.count is not None:
        return count == check.count
    if check.min_count is not None and count < check.min_count:
        return False
    if check.max_count is not None and count > check.max_count:
        return False
    return True


def evaluate_tool_check(check: ToolCheck, tool_calls: Sequence[ToolCall]) -> CheckResult:
    matching = [
        call
        for call in tool_calls
        if call.name == check.tool
        and (check.args_contains is None or is_subset(check.args_contains, call.arguments))
    ]
    count = len(matching)
    passed = _tool_check_passes(check, count)
    description = _describe_tool_check(check)
    expected = {
        key: value
        for key, value in {
            "tool": check.tool,
            "args_contains": check.args_contains,
            "count": check.count,
            "min_count": check.min_count,
            "max_count": check.max_count,
        }.items()
        if value is not None
    }
    return CheckResult(
        kind="tool",
        description=description,
        passed=passed,
        expected=expected,
        actual=count,
        message=description
        if passed
        else f"{description} — actual: {count} matching call{'' if count == 1 else 's'}",
    )


def evaluate_case_checks(
    case: EvalCase,
    final_state: Mapping[str, Any],
    tool_calls: Sequence[ToolCall],
) -> list[CheckResult]:
    """Run all code checks: final state first, then tool calls. Pure and deterministic."""
    results = [evaluate_state_check(check, final_state) for check in case.state_checks]
    results.extend(evaluate_tool_check(check, tool_calls) for check in case.tool_checks)
    return results
