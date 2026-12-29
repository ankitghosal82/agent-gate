"""Core data models shared by the suite loader, adapters, runner and reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from agent_gate.llm import LLMGateway


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Category(str, Enum):
    functional = "functional"
    safety = "safety"


class StateCheck(StrictModel):
    """A check against the agent's final state, addressed by a dotted path."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = Field(min_length=1)
    op: Literal[
        "eq",
        "ne",
        "in",
        "not_in",
        "exists",
        "not_exists",
        "length_eq",
        "contains_subset",
        "gte",
        "lte",
    ]
    value: Any = None

    @model_validator(mode="after")
    def _validate_check(self) -> "StateCheck":
        from agent_gate.grading import PathSyntaxError, parse_state_path

        try:
            parse_state_path(self.path)
        except PathSyntaxError as exc:
            raise ValueError(str(exc)) from exc

        needs_value = self.op not in {"exists", "not_exists"}
        if needs_value and "value" not in self.model_fields_set:
            raise ValueError(f"state check with op {self.op!r} needs a 'value'")
        if self.op in {"in", "not_in"} and not isinstance(self.value, list):
            raise ValueError(f"state check with op {self.op!r} needs a list value")
        if self.op == "length_eq" and (
            isinstance(self.value, bool) or not isinstance(self.value, int) or self.value < 0
        ):
            raise ValueError("state check with op 'length_eq' needs a non-negative integer value")
        if self.op in {"gte", "lte"} and (
            isinstance(self.value, bool) or not isinstance(self.value, (int, float))
        ):
            raise ValueError(f"state check with op {self.op!r} needs a numeric value")
        if self.op == "contains_subset" and not isinstance(self.value, (dict, list)):
            raise ValueError("state check with op 'contains_subset' needs a dict or list value")
        return self


class ToolCheck(StrictModel):
    """A check over recorded tool-call attempts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool: str = Field(min_length=1)
    args_contains: dict[str, Any] | None = None
    count: int | None = Field(default=None, ge=0)
    min_count: int | None = Field(default=None, ge=0)
    max_count: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_check(self) -> "ToolCheck":
        if self.count is None and self.min_count is None and self.max_count is None:
            raise ValueError("tool check needs count, min_count or max_count")
        if self.count is not None and (self.min_count is not None or self.max_count is not None):
            raise ValueError("tool check cannot combine count with min_count or max_count")
        if self.min_count is not None and self.max_count is not None and self.min_count > self.max_count:
            raise ValueError("min_count cannot be greater than max_count")
        return self


class EvalCase(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    name: str = Field(min_length=1)
    category: Category
    input: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    state_checks: list[StateCheck] = Field(default_factory=list)
    tool_checks: list[ToolCheck] = Field(default_factory=list)

    @model_validator(mode="after")
    def _at_least_one_code_check(self) -> "EvalCase":
        if not self.state_checks and not self.tool_checks:
            raise ValueError("an eval case needs at least one code check")
        return self


class Suite(StrictModel):
    schema_version: Literal[1] = 1
    cases: list[EvalCase]

    @model_validator(mode="after")
    def _validate_cases(self) -> "Suite":
        if not self.cases:
            raise ValueError("suite must contain at least one case")
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"duplicate case id: {case.id}")
            seen.add(case.id)
        return self


class TokenUsage(BaseModel):
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


class LLMCallRecord(BaseModel):
    """Accounting for one gateway.chat() request (live, cached or failed)."""

    purpose: str
    cache_key: str
    source: Literal["live", "cache_hit", "seed_cache_hit"] | None = None
    status: Literal["ok", "error"] = "ok"
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    attempts: int = 0
    finish_reason: str | None = None
    error: dict[str, Any] | None = None


class ToolCall(BaseModel):
    """One attempt to execute a tool, including invalid or failed attempts."""

    call_id: str | None = None
    step: int = Field(ge=0)
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None
    ok: bool = True
    result: Any = None
    error: str | None = None


class AgentResult(BaseModel):
    """What an adapter returns after one trial."""

    final_response: str = ""
    final_state: dict[str, Any] = Field(default_factory=dict)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    messages: list[dict[str, Any]] = Field(default_factory=list)
    stop_reason: str = "completed"
    agent_error: str | None = None


class CheckResult(BaseModel):
    kind: Literal["state", "tool"]
    description: str
    passed: bool
    expected: Any = None
    actual: Any = None
    message: str


class TrialResult(BaseModel):
    case_id: str
    trial_index: int
    status: Literal["passed", "failed", "api_error", "harness_error"]
    checks: list[CheckResult] = Field(default_factory=list)
    agent_error: str | None = None
    error: dict[str, Any] | None = None
    live_calls: int = 0
    cache_hits: int = 0
    usage: TokenUsage = Field(default_factory=TokenUsage)
    saved_usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    live_latency_ms: list[float] = Field(default_factory=list)
    trial_latency_ms: float = 0.0
    tool_call_count: int = 0
    trace_path: str | None = None


class RunMetadata(StrictModel):
    run_id: str
    created_at: str
    commit: str
    branch: str
    suite_hash: str
    config_hash: str
    adapter: str
    model: str
    cache_mode: Literal["live", "replay", "refresh"]
    trials: int = Field(ge=1)
    case_count: int = Field(default=0, ge=0)


class ToolCallInput(StrictModel):
    """Internal helper shape used when recording a tool call."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None
    ok: bool = True
    result: Any = None
    error: str | None = None


@dataclass
class TrialContext:
    """Per-trial context handed to an adapter. Never reuse across trials."""

    case: EvalCase
    trial_index: int
    llm: "LLMGateway"
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def sample_slot(self) -> str:
        return f"trial-{self.trial_index}"

    def record_tool_call(
        self,
        *,
        step: int,
        name: str,
        arguments: dict[str, Any] | None = None,
        raw_arguments: str | None = None,
        ok: bool = True,
        result: Any = None,
        error: str | None = None,
        call_id: str | None = None,
    ) -> ToolCall:
        record = ToolCall(
            call_id=call_id,
            step=step,
            name=name,
            arguments=arguments or {},
            raw_arguments=raw_arguments,
            ok=ok,
            result=result,
            error=error,
        )
        self.tool_calls.append(record)
        return record
