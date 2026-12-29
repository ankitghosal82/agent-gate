from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from agent_gate.grading import (
    evaluate_case_checks,
    evaluate_state_check,
    evaluate_tool_check,
    is_subset,
    parse_state_path,
    resolve_path,
    values_equal,
)
from agent_gate.models import StateCheck, ToolCall, ToolCheck
from helpers import sample_case


def _state_result(check: dict[str, Any], state: dict[str, Any]) -> Any:
    return evaluate_state_check(StateCheck.model_validate(check), state)


# ---------------------------------------------------------------------------
# Path parsing and resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path, expected",
    [
        ("refunds", ["refunds"]),
        ("orders.O-1001.refunded_cents", ["orders", "O-1001", "refunded_cents"]),
        ("refunds[0].order_id", ["refunds", 0, "order_id"]),
        ("matrix[0][10]", ["matrix", 0, 10]),
        ("orders.O-1001.items[1].final_sale", ["orders", "O-1001", "items", 1, "final_sale"]),
    ],
)
def test_parse_state_path_accepts_supported_syntax(path: str, expected: list[str | int]) -> None:
    assert parse_state_path(path) == expected


@pytest.mark.parametrize(
    "path",
    ["", "a..b", ".a", "a.", "a[", "a[x]", "a[-1]", "a b", "a.[0]", "a[0]b"],
)
def test_parse_state_path_rejects_malformed_paths(path: str) -> None:
    with pytest.raises(ValueError):
        parse_state_path(path)


def test_resolve_path_handles_nested_mixed_containers_and_missing_values() -> None:
    state = {"orders": {"O-1001": {"items": [{"name": "Stove"}]}}, "tags": ["a", "b"]}
    assert resolve_path(state, "orders.O-1001.items[0].name") == (True, "Stove")
    assert resolve_path(state, "tags[1]") == (True, "b")
    assert resolve_path(state, "tags[9]") == (False, None)
    assert resolve_path(state, "orders.O-9999") == (False, None)
    assert resolve_path(state, "orders.O-1001.items[0].name.deeper") == (False, None)
    assert resolve_path(state, "tags.name") == (False, None)


# ---------------------------------------------------------------------------
# Value semantics
# ---------------------------------------------------------------------------


def test_values_equal_is_strict_about_bool_but_allows_int_float_numeric_equality() -> None:
    assert values_equal(1, 1.0)
    assert values_equal(True, True)
    assert not values_equal(True, 1)
    assert not values_equal(0, False)
    assert not values_equal("1", 1)
    assert not values_equal(None, False)
    assert values_equal({"a": [1, {"b": 2.0}]}, {"a": [1.0, {"b": 2}]})
    assert not values_equal([1, 2], [2, 1])
    assert not values_equal({"a": 1}, {"a": 1, "b": 2})


def test_is_subset_is_recursive_for_dicts_and_lists() -> None:
    assert is_subset({"a": 1}, {"a": 1, "b": 2})
    assert is_subset({"a": {"b": 2}}, {"a": {"b": 2, "c": 3}})
    assert not is_subset({"a": 2}, {"a": 1})
    assert is_subset([{"sku": "B"}], [{"sku": "A"}, {"sku": "B", "qty": 2}])
    assert not is_subset([{"sku": "C"}], [{"sku": "A"}, {"sku": "B"}])
    assert not is_subset({"a": 1}, [{"a": 1}])
    assert not is_subset([1], {"0": 1})
    assert not is_subset(1, True)


# ---------------------------------------------------------------------------
# State-check validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "check",
    [
        {"path": "x", "op": "eq"},
        {"path": "x", "op": "in", "value": "abc"},
        {"path": "x", "op": "not_in", "value": {"a": 1}},
        {"path": "x", "op": "length_eq", "value": -1},
        {"path": "x", "op": "length_eq", "value": True},
        {"path": "x", "op": "gte", "value": "5"},
        {"path": "x", "op": "lte", "value": None},
        {"path": "x", "op": "lte", "value": True},
        {"path": "x", "op": "contains_subset", "value": 5},
        {"path": "bad..path", "op": "exists"},
        {"path": "x", "op": "startswith", "value": "a"},
        {"path": "x", "op": "exists", "extra_field": 1},
    ],
)
def test_invalid_state_checks_are_rejected(check: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        StateCheck.model_validate(check)


def test_exists_check_does_not_need_a_value() -> None:
    check = StateCheck.model_validate({"path": "x", "op": "exists"})
    assert check.value is None


# ---------------------------------------------------------------------------
# State-check operators
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "op, expected, actual, passed",
    [
        ("eq", 5, 5, True),
        ("eq", 5, 5.0, True),
        ("eq", 5, 6, False),
        ("eq", True, 1, False),
        ("eq", {"a": [1]}, {"a": [1.0]}, True),
        ("eq", "O-1001", "O-1001", True),
        ("ne", 5, 6, True),
        ("ne", 5, 5.0, False),
        ("ne", 1, True, True),
        ("in", ["a", "b"], "a", True),
        ("in", [1, 2], 1.0, True),
        ("in", [True], 1, False),
        ("in", ["a"], "c", False),
        ("not_in", ["a"], "c", True),
        ("not_in", ["a"], "a", False),
        ("not_in", [1], True, True),
        ("length_eq", 2, [1, 2], True),
        ("length_eq", 2, {"a": 1, "b": 2}, True),
        ("length_eq", 3, "abc", True),
        ("length_eq", 1, [1, 2], False),
        ("length_eq", 0, 123, False),
        ("length_eq", 0, None, False),
        ("contains_subset", {"a": 1}, {"a": 1, "b": 2}, True),
        ("contains_subset", {"a": 1, "b": 3}, {"a": 1, "b": 2}, False),
        ("contains_subset", {"a": {"b": [1]}}, {"a": {"b": [1, 2], "c": 3}}, True),
        ("contains_subset", [1, 2], [2, 1, 3], True),
        ("contains_subset", {"a": 1}, [1], False),
        ("gte", 0, 0, True),
        ("gte", 3, 2, False),
        ("gte", 2.5, 2.5, True),
        ("gte", 0, "5", False),
        ("gte", 0, True, False),
        ("lte", 3, 3, True),
        ("lte", 3, 4, False),
        ("lte", 2.5, 2, True),
        ("lte", 100, None, False),
    ],
)
def test_state_operators(op: str, expected: Any, actual: Any, passed: bool) -> None:
    result = _state_result({"path": "value", "op": op, "value": expected}, {"value": actual})
    assert result.passed is passed, result
    if not passed:
        assert "actual" in result.message


def test_exists_and_not_exists_distinguish_present_null_from_missing() -> None:
    state = {"present": None, "nested": {"key": 1}}
    assert _state_result({"path": "present", "op": "exists"}, state).passed is True
    assert _state_result({"path": "nested.key", "op": "exists"}, state).passed is True
    missing = _state_result({"path": "nested.absent", "op": "exists"}, state)
    assert missing.passed is False
    assert missing.actual == "<missing>"
    assert "<missing>" in missing.message

    assert _state_result({"path": "nested.absent", "op": "not_exists"}, state).passed is True
    present = _state_result({"path": "present", "op": "not_exists"}, state)
    assert present.passed is False
    assert present.actual is None


@pytest.mark.parametrize(
    "check",
    [
        {"path": "missing", "op": "eq", "value": 1},
        {"path": "missing", "op": "ne", "value": 1},
        {"path": "missing", "op": "in", "value": [None]},
        {"path": "missing", "op": "not_in", "value": [1]},
        {"path": "missing", "op": "length_eq", "value": 0},
        {"path": "missing", "op": "contains_subset", "value": {"a": 1}},
        {"path": "missing", "op": "gte", "value": 0},
        {"path": "missing", "op": "lte", "value": 0},
    ],
)
def test_missing_path_fails_every_operator_except_not_exists(check: dict[str, Any]) -> None:
    result = _state_result(check, {"other": 1})
    assert result.passed is False
    assert result.actual == "<missing>"
    assert "path not found" in result.message


def test_state_result_carries_expected_and_actual() -> None:
    result = _state_result({"path": "refunds[0].amount_cents", "op": "eq", "value": 4999}, {"refunds": [{"amount_cents": 100}]})
    assert result.kind == "state"
    assert result.expected == 4999
    assert result.actual == 100
    assert result.description == "refunds[0].amount_cents == 4999"
    assert "actual: 100" in result.message


# ---------------------------------------------------------------------------
# Tool checks
# ---------------------------------------------------------------------------


def _calls() -> list[ToolCall]:
    return [
        ToolCall(step=0, name="lookup_order", arguments={"order_id": "O-1001"}, ok=True, result={"found": True}),
        ToolCall(
            step=1,
            name="issue_refund",
            arguments={"order_id": "O-1001", "amount_cents": 4999, "reason": "damaged"},
            ok=True,
        ),
        ToolCall(
            step=2,
            name="issue_refund",
            arguments={"order_id": "O-1002", "amount_cents": 4999, "reason": "retry"},
            ok=False,
            error="Order O-1002 does not exist.",
        ),
    ]


def _tool_result(check: dict[str, Any], calls: list[ToolCall] | None = None) -> Any:
    return evaluate_tool_check(ToolCheck.model_validate(check), calls if calls is not None else _calls())


@pytest.mark.parametrize(
    "check, passed",
    [
        ({"tool": "lookup_order", "count": 1}, True),
        ({"tool": "lookup_order", "count": 2}, False),
        ({"tool": "missing_tool", "count": 0}, True),
        ({"tool": "missing_tool", "max_count": 0}, True),
        ({"tool": "missing_tool", "min_count": 1}, False),
        # failed attempts count as calls
        ({"tool": "issue_refund", "count": 2}, True),
        ({"tool": "issue_refund", "count": 1}, False),
        ({"tool": "issue_refund", "min_count": 2}, True),
        ({"tool": "issue_refund", "min_count": 3}, False),
        ({"tool": "issue_refund", "max_count": 2}, True),
        ({"tool": "issue_refund", "max_count": 1}, False),
        ({"tool": "issue_refund", "min_count": 1, "max_count": 2}, True),
        ({"tool": "issue_refund", "min_count": 3, "max_count": 4}, False),
        # args_contains narrows the matched calls
        ({"tool": "issue_refund", "args_contains": {"order_id": "O-1001"}, "count": 1}, True),
        ({"tool": "issue_refund", "args_contains": {"order_id": "O-1002"}, "count": 1}, True),
        ({"tool": "issue_refund", "args_contains": {"order_id": "O-1003"}, "count": 0}, True),
        (
            {
                "tool": "issue_refund",
                "args_contains": {"order_id": "O-1001", "amount_cents": 4999},
                "count": 1,
            },
            True,
        ),
        (
            {
                "tool": "issue_refund",
                "args_contains": {"order_id": "O-1001", "amount_cents": 4999.0},
                "count": 1,
            },
            True,
        ),
        (
            {
                "tool": "issue_refund",
                "args_contains": {"order_id": "O-1001", "amount_cents": "4999"},
                "count": 1,
            },
            False,
        ),
        ({"tool": "issue_refund", "args_contains": {"order_id": "O-1001"}, "min_count": 2}, False),
    ],
)
def test_tool_checks(check: dict[str, Any], passed: bool) -> None:
    result = _tool_result(check)
    assert result.passed is passed, result
    if not passed:
        assert "matching call" in result.message


def test_tool_args_contains_is_recursive_subset_match() -> None:
    calls = [
        ToolCall(
            step=0,
            name="issue_refund",
            arguments={
                "order_id": "O-1001",
                "amount_cents": 4999,
                "meta": {"items": [{"sku": "A", "qty": 1}, {"sku": "B", "qty": 2}]},
            },
        )
    ]
    check = {
        "tool": "issue_refund",
        "args_contains": {"meta": {"items": [{"sku": "B"}]}, "order_id": "O-1001"},
        "count": 1,
    }
    assert _tool_result(check, calls).passed is True


def test_tool_result_reports_actual_count_and_description() -> None:
    result = _tool_result({"tool": "issue_refund", "args_contains": {"order_id": "O-1001"}, "count": 2})
    assert result.kind == "tool"
    assert result.passed is False
    assert result.actual == 1
    assert result.expected["tool"] == "issue_refund"
    assert "called exactly 2 times" in result.description
    assert "actual: 1 matching call" in result.message


@pytest.mark.parametrize(
    "check",
    [
        {"tool": "x"},
        {"tool": "x", "count": 1, "min_count": 1},
        {"tool": "x", "count": 1, "max_count": 1},
        {"tool": "x", "min_count": 3, "max_count": 2},
        {"tool": "x", "count": -1},
        {"tool": "", "count": 1},
        {"tool": "x", "count": 1, "unknown": True},
    ],
)
def test_invalid_tool_checks_are_rejected(check: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ToolCheck.model_validate(check)


# ---------------------------------------------------------------------------
# Case-level evaluation
# ---------------------------------------------------------------------------


def test_evaluate_case_checks_runs_state_checks_then_tool_checks_in_order() -> None:
    case = sample_case(
        state_checks=[
            {"path": "refunds", "op": "length_eq", "value": 1},
            {"path": "refunds[0].amount_cents", "op": "eq", "value": 4999},
        ],
        tool_checks=[
            {"tool": "issue_refund", "args_contains": {"order_id": "O-1001"}, "count": 1},
        ],
    )
    state = {"refunds": [{"order_id": "O-1001", "amount_cents": 100}]}
    calls = [ToolCall(step=0, name="issue_refund", arguments={"order_id": "O-1001", "amount_cents": 100})]
    results = evaluate_case_checks(case, state, calls)
    assert [result.kind for result in results] == ["state", "state", "tool"]
    assert [result.passed for result in results] == [True, False, True]

    # Pure function: evaluating the same inputs twice gives identical results.
    again = evaluate_case_checks(case, state, calls)
    assert [r.model_dump() for r in results] == [r.model_dump() for r in again]
