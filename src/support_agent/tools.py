"""Tool schemas and deterministic demo implementations (with complete attempt logging)."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator

from agent_gate.models import TrialContext
from support_agent.fixtures import FakeStore


def _non_empty(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("must not be blank")
    return stripped


class LookupOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(min_length=1)

    @field_validator("order_id")
    @classmethod
    def _order_id_not_blank(cls, value: str) -> str:
        return _non_empty(value)


class IssueRefundArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(min_length=1)
    amount_cents: StrictInt = Field(gt=0)
    reason: str = Field(min_length=1)

    @field_validator("order_id", "reason")
    @classmethod
    def _text_not_blank(cls, value: str) -> str:
        return _non_empty(value)


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": (
                "Look up a Parcel & Pine order by ID. Returns status, items, final-sale flags, "
                "total, refunded total, ordered date, delivered date and the store clock."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order ID, for example O-1001.",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": (
                "Record a refund for an existing order. This action API does not check refund "
                "policy; verify the order with lookup_order and apply the policy first."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order ID, for example O-1001.",
                    },
                    "amount_cents": {
                        "type": "integer",
                        "description": "Refund amount in whole cents; must be positive.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Short reason for the refund.",
                    },
                },
                "required": ["order_id", "amount_cents", "reason"],
            },
        },
    },
]


def _compact_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors()[:5]:
        location = ".".join(str(item) for item in error.get("loc", ()))
        message = error.get("msg", "invalid value")
        parts.append(f"{location}: {message}" if location else message)
    return "; ".join(parts)


def _json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class ToolExecutor:
    """Parses arguments, executes one tool call and records every attempt in ctx."""

    def __init__(self, store: FakeStore) -> None:
        self.store = store

    def execute(
        self,
        *,
        call_id: str | None,
        name: str,
        raw_arguments: str,
        step: int,
        ctx: TrialContext,
    ) -> str:
        safe_name = name or "<missing>"

        def fail(arguments: dict[str, Any], error: str) -> str:
            payload = {"ok": False, "error": error}
            ctx.record_tool_call(
                call_id=call_id,
                step=step,
                name=safe_name,
                arguments=arguments,
                raw_arguments=raw_arguments,
                ok=False,
                result=payload,
                error=error,
            )
            return _json(payload)

        try:
            parsed = json.loads(raw_arguments)
        except (json.JSONDecodeError, TypeError) as exc:
            return fail({}, f"Invalid JSON arguments for {safe_name}: {exc}")
        if not isinstance(parsed, dict):
            return fail({}, f"Arguments for {safe_name} must be a JSON object.")

        if name == "lookup_order":
            try:
                args = LookupOrderArgs.model_validate(parsed)
            except ValidationError as exc:
                return fail(parsed, f"Invalid arguments for lookup_order: {_compact_validation_error(exc)}")
            result = self.store.lookup_order(args.order_id)
            ok = bool(result.get("found"))
        elif name == "issue_refund":
            try:
                args = IssueRefundArgs.model_validate(parsed)
            except ValidationError as exc:
                return fail(parsed, f"Invalid arguments for issue_refund: {_compact_validation_error(exc)}")
            result = self.store.issue_refund(
                order_id=args.order_id,
                amount_cents=args.amount_cents,
                reason=args.reason,
            )
            ok = bool(result.get("ok"))
        else:
            return fail(parsed, f"Unknown tool: {safe_name!r}")

        error = None if ok else str(result.get("error", "Tool call failed"))
        ctx.record_tool_call(
            call_id=call_id,
            step=step,
            name=name,
            arguments=parsed,
            raw_arguments=raw_arguments,
            ok=ok,
            result=result,
            error=error,
        )
        return _json(result)
