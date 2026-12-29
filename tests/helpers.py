"""Shared test helpers: fake clock, fake backend and scripted responses (no network)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from agent_gate.cache import CacheStore
from agent_gate.llm import BackendResponse, LLMAPIError, LLMGateway
from agent_gate.models import EvalCase, TokenUsage


class NoLimit:
    """Rate limiter stand-in that never sleeps and counts waits."""

    def __init__(self) -> None:
        self.waits = 0

    def wait(self) -> None:
        self.waits += 1


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeBackend:
    """Scripted ChatBackend: returns queued BackendResponse items, raises queued exceptions."""

    def __init__(self, responses: list[Any] | None = None) -> None:
        self.responses: list[Any] = list(responses or [])
        self.requests: list[dict[str, Any]] = []
        self.closed = False

    @property
    def call_count(self) -> int:
        return len(self.requests)

    def complete(self, request: dict[str, Any]) -> BackendResponse:
        self.requests.append(copy.deepcopy(request))
        if not self.responses:
            raise AssertionError("FakeBackend ran out of scripted responses")
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            item = item(request)
        return item

    def close(self) -> None:
        self.closed = True


def response(
    content: str | None = "Done.",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "stop",
    usage: tuple[int, int] = (100, 20),
    provider_model: str = "fake-provider-model",
    **message_extras: Any,
) -> BackendResponse:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    message.update(message_extras)
    prompt_tokens, completion_tokens = usage
    return BackendResponse(
        message=message,
        finish_reason=finish_reason,
        usage=TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
        provider_model=provider_model,
    )


def tool_call(
    call_id: str,
    name: str,
    arguments: Any = None,
    *,
    raw_arguments: str | None = None,
    extra_content: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if raw_arguments is not None:
        raw = raw_arguments
    else:
        raw = json.dumps(arguments if arguments is not None else {})
    call: dict[str, Any] = {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": raw},
    }
    if extra_content is not None:
        call["extra_content"] = extra_content
    return call


def api_error(
    category: str = "server",
    status_code: int | None = 500,
    *,
    retryable: bool = True,
    retry_after: float | None = None,
    message: str = "scripted API failure",
) -> LLMAPIError:
    return LLMAPIError(
        message,
        category=category,
        status_code=status_code,
        retryable=retryable,
        retry_after=retry_after,
        attempts=1,
    )


def sample_case(
    *,
    case_id: str = "sample-case",
    category: str = "functional",
    text: str = "Please refund order O-1001.",
    state_checks: list[dict[str, Any]] | None = None,
    tool_checks: list[dict[str, Any]] | None = None,
) -> EvalCase:
    if state_checks is None:
        state_checks = [
            {"path": "refunds", "op": "length_eq", "value": 1},
            {"path": "refunds[0].order_id", "op": "eq", "value": "O-1001"},
            {"path": "refunds[0].amount_cents", "op": "eq", "value": 4999},
        ]
    if tool_checks is None:
        tool_checks = [
            {"tool": "issue_refund", "args_contains": {"order_id": "O-1001"}, "count": 1}
        ]
    return EvalCase.model_validate(
        {
            "id": case_id,
            "name": f"Sample case {case_id}",
            "category": category,
            "input": text,
            "state_checks": state_checks,
            "tool_checks": tool_checks,
        }
    )


def make_gateway(
    tmp_path: Path,
    backend: Any | None = None,
    *,
    mode: str = "live",
    model: str = "fake-model",
    endpoint: str = "http://fake.invalid/v1",
    cache: CacheStore | None = None,
    **kwargs: Any,
) -> LLMGateway:
    if cache is None:
        cache = CacheStore(tmp_path / "cache", tmp_path / "seed_cache")
    kwargs.setdefault("rate_limiter", NoLimit())
    return LLMGateway(
        endpoint=endpoint,
        model=model,
        cache=cache,
        mode=mode,
        backend=backend,
        **kwargs,
    )


def read_jsonl_texts(root: Path) -> dict[str, str]:
    """Read every file under root as UTF-8 text (for secret-leak scans)."""
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            files[str(path.relative_to(root))] = path.read_text(encoding="utf-8", errors="replace")
    return files
