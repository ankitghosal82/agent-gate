from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest
from openai.types.chat import ChatCompletion

from agent_gate.cache import CacheMissError, CacheStore, build_request
from agent_gate.llm import (
    ConfigurationError,
    LLMAPIError,
    OpenAIBackend,
    RateLimiter,
    map_sdk_exception,
    normalize_sdk_message,
)
from helpers import FakeBackend, FakeClock, NoLimit, api_error, make_gateway, response, tool_call

TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_order",
        "description": "Look up an order.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
}

MESSAGES = [{"role": "user", "content": "hello"}]


def _chat(gateway: Any, *, slot: str = "trial-0", messages: Any = None, purpose: str = "agent") -> Any:
    return gateway.chat(
        purpose=purpose,
        messages=messages if messages is not None else MESSAGES,
        tools=[TOOL],
        tool_choice="auto",
        params={"temperature": 0.0},
        sample_slot=slot,
    )


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------


def test_rate_limiter_enforces_minimum_interval() -> None:
    clock = FakeClock()
    limiter = RateLimiter(60, clock=clock.clock, sleep=clock.sleep)  # one call per second
    limiter.wait()
    assert clock.sleeps == []
    limiter.wait()
    assert clock.sleeps == [pytest.approx(1.0)]
    # Explicitly advance the clock past the interval: no additional sleep.
    clock.now += 5.0
    limiter.wait()
    assert clock.sleeps == [pytest.approx(1.0)]


def test_rate_limiter_waits_remaining_part_of_interval() -> None:
    clock = FakeClock()
    limiter = RateLimiter(120, clock=clock.clock, sleep=clock.sleep)  # 0.5s interval
    limiter.wait()
    clock.now += 0.2
    limiter.wait()
    assert clock.sleeps == [pytest.approx(0.3)]
    assert clock.now == pytest.approx(0.5)


@pytest.mark.parametrize("rpm", [0, -1, float("nan"), float("inf")])
def test_rate_limiter_rejects_bad_rpm(rpm: float) -> None:
    with pytest.raises(ValueError):
        RateLimiter(rpm)


# ---------------------------------------------------------------------------
# Gateway: live, cache hit, replay, refresh
# ---------------------------------------------------------------------------


def test_live_call_writes_cache_entry_and_accounting(tmp_path: Path) -> None:
    backend = FakeBackend([response("Hello", usage=(120, 30))])
    gateway = make_gateway(tmp_path, backend, mode="live")

    result = _chat(gateway)

    assert result.content == "Hello"
    assert result.finish_reason == "stop"
    assert result.source == "live"
    assert result.attempts == 1
    assert result.usage.prompt_tokens == 120
    assert result.usage.completion_tokens == 30
    assert result.usage.total_tokens == 150
    assert result.provider_model == "fake-provider-model"
    assert result.latency_ms >= 0.0
    assert backend.call_count == 1

    assert len(gateway.calls) == 1
    record = gateway.calls[0]
    assert record.source == "live"
    assert record.status == "ok"
    assert record.purpose == "agent"
    assert record.attempts == 1
    assert record.finish_reason == "stop"
    assert record.usage.total_tokens == 150
    assert record.cache_key == result.cache_key
    assert len(record.cache_key) == 64

    files = list((tmp_path / "cache").rglob("*.json"))
    assert len(files) == 1
    entry = json.loads(files[0].read_text(encoding="utf-8"))
    assert entry["key"] == result.cache_key
    assert entry["request"]["endpoint"] == "http://fake.invalid/v1"
    assert entry["request"]["model"] == "fake-model"
    assert entry["response"]["message"]["content"] == "Hello"
    assert entry["response"]["usage"]["total_tokens"] == 150
    assert entry["meta"]["recorded_at"].endswith("Z")


def test_second_live_run_hits_cache_and_makes_zero_backend_calls(tmp_path: Path) -> None:
    first_backend = FakeBackend([response("Hello", usage=(120, 30))])
    first = make_gateway(tmp_path, first_backend, mode="live")
    first_result = _chat(first)
    assert first_result.source == "live"

    second_backend = FakeBackend([])  # would fail if called
    second = make_gateway(tmp_path, second_backend, mode="live")
    second_result = _chat(second)

    assert second_result.source == "cache_hit"
    assert second_result.content == "Hello"
    assert second_result.attempts == 0
    assert second_result.latency_ms == 0.0
    assert second_result.cache_key == first_result.cache_key
    assert second_backend.call_count == 0
    assert len(second.calls) == 1
    assert second.calls[0].source == "cache_hit"
    assert second.calls[0].usage.total_tokens == 150


def test_replay_serves_seed_cache_with_no_backend(tmp_path: Path) -> None:
    backend = FakeBackend([response("From seed", usage=(50, 5))])
    cache_dir = tmp_path / "cache"
    seed_dir = tmp_path / "seed"
    live = make_gateway(tmp_path, backend, mode="live", cache=CacheStore(cache_dir, seed_dir))
    live_result = _chat(live)

    # Simulate committing the recording as a read-only seed: move it out of the writable cache.
    for path in list(cache_dir.rglob("*.json")):
        target = seed_dir / path.relative_to(cache_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        path.replace(target)
    assert list(cache_dir.rglob("*.json")) == []

    replay = make_gateway(tmp_path, None, mode="replay", cache=CacheStore(cache_dir, seed_dir))
    result = _chat(replay)

    assert result.source == "seed_cache_hit"
    assert result.content == "From seed"
    assert result.cache_key == live_result.cache_key
    assert result.attempts == 0
    assert replay.calls[0].source == "seed_cache_hit"
    assert replay.calls[0].usage.total_tokens == 55
    # Replay must never write into the cache or seed directories.
    assert list(cache_dir.rglob("*.json")) == []
    assert len(list(seed_dir.rglob("*.json"))) == 1


def test_replay_cache_miss_is_a_hard_error_and_never_calls_backend(tmp_path: Path) -> None:
    backend = FakeBackend([response("must not be used")])
    gateway = make_gateway(tmp_path, backend, mode="replay")

    with pytest.raises(CacheMissError) as excinfo:
        _chat(gateway)

    error = excinfo.value
    assert error.reason == "missing"
    assert error.purpose == "agent"
    assert error.model == "fake-model"
    assert error.key is not None and len(error.key) == 64
    assert error.to_dict()["type"] == "cache_miss"
    assert backend.call_count == 0
    assert len(gateway.calls) == 1
    record = gateway.calls[0]
    assert record.status == "error"
    assert record.source is None
    assert record.cache_key == error.key
    assert record.error is not None and record.error["type"] == "cache_miss"
    assert list((tmp_path / "cache").rglob("*.json")) == []


def test_replay_treats_corrupt_cache_entry_as_error(tmp_path: Path) -> None:
    backend = FakeBackend([response("Hello")])
    live = make_gateway(tmp_path, backend, mode="live")
    _chat(live)
    entry_path = next((tmp_path / "cache").rglob("*.json"))
    entry_path.write_text("{broken json", encoding="utf-8")

    replay = make_gateway(tmp_path, None, mode="replay")
    with pytest.raises(CacheMissError) as excinfo:
        _chat(replay)
    assert excinfo.value.reason == "corrupt_cache"
    assert replay.calls[0].error is not None
    assert replay.calls[0].error["reason"] == "corrupt_cache"


def test_refresh_bypasses_cache_and_replaces_the_entry(tmp_path: Path) -> None:
    backend = FakeBackend([response("first"), response("second")])
    live = make_gateway(tmp_path, backend, mode="live")
    assert _chat(live).content == "first"

    assert _chat(make_gateway(tmp_path, None, mode="replay")).content == "first"

    refresh = make_gateway(tmp_path, backend, mode="refresh")
    refreshed = _chat(refresh)
    assert refreshed.source == "live"
    assert refreshed.content == "second"
    assert backend.call_count == 2
    assert len(list((tmp_path / "cache").rglob("*.json"))) == 1

    assert _chat(make_gateway(tmp_path, None, mode="replay")).content == "second"


def test_prompt_change_changes_key_and_forces_a_miss(tmp_path: Path) -> None:
    backend = FakeBackend([response("first"), response("second")])
    live = make_gateway(tmp_path, backend, mode="live")
    v1 = [{"role": "system", "content": "Policy v1"}, {"role": "user", "content": "hi"}]
    v2 = [{"role": "system", "content": "Policy v2"}, {"role": "user", "content": "hi"}]

    first = _chat(live, messages=v1)
    with pytest.raises(CacheMissError):
        _chat(make_gateway(tmp_path, None, mode="replay"), messages=v2)

    second = _chat(live, messages=v2)
    assert second.cache_key != first.cache_key
    assert second.content == "second"
    assert backend.call_count == 2
    assert len(list((tmp_path / "cache").rglob("*.json"))) == 2

    # Both recordings are usable afterwards.
    replay = make_gateway(tmp_path, None, mode="replay")
    assert _chat(replay, messages=v1).content == "first"
    assert _chat(replay, messages=v2).content == "second"


def test_trial_slots_are_independent_and_within_slot_calls_hit_cache(tmp_path: Path) -> None:
    backend = FakeBackend([response("slot zero"), response("slot one")])
    gateway = make_gateway(tmp_path, backend, mode="live")

    zero = _chat(gateway, slot="trial-0")
    one = _chat(gateway, slot="trial-1")
    zero_again = _chat(gateway, slot="trial-0")

    assert zero.content == "slot zero"
    assert one.content == "slot one"
    assert zero.cache_key != one.cache_key
    assert zero_again.source == "cache_hit"
    assert zero_again.content == "slot zero"
    assert zero_again.cache_key == zero.cache_key
    assert backend.call_count == 2


def test_purpose_separates_cache_entries(tmp_path: Path) -> None:
    backend = FakeBackend([response("agent answer"), response("judge answer")])
    gateway = make_gateway(tmp_path, backend, mode="live")
    agent = _chat(gateway, purpose="agent")
    judge = _chat(gateway, purpose="judge")
    assert agent.cache_key != judge.cache_key
    assert judge.content == "judge answer"
    assert backend.call_count == 2
    assert len(list((tmp_path / "cache").rglob("*.json"))) == 2


def test_provider_extras_survive_live_cache_and_replay(tmp_path: Path) -> None:
    signature = {"google": {"thought_signature": "sig-xyz"}}
    call = tool_call("call_1", "lookup_order", {"order_id": "O-1001"}, extra_content=signature)
    backend = FakeBackend(
        [
            response(None, tool_calls=[call], finish_reason="tool_calls"),
            response("All done"),
        ]
    )
    live = make_gateway(tmp_path, backend, mode="live")

    first = _chat(live, messages=MESSAGES)
    assert first.tool_calls[0]["extra_content"] == signature

    follow_up = [
        *MESSAGES,
        first.message,
        {"role": "tool", "tool_call_id": "call_1", "content": '{"found": true}'},
    ]
    second = _chat(live, messages=follow_up)
    assert second.content == "All done"
    # The replayed request sent to the provider must carry the signature unchanged.
    sent = backend.requests[1]["messages"]
    assert sent[1]["tool_calls"][0]["extra_content"] == signature

    # Replay from cache returns the identical assistant message with extras.
    replay = make_gateway(tmp_path, None, mode="replay")
    replayed = _chat(replay, messages=MESSAGES)
    assert replayed.source == "cache_hit"
    assert replayed.message == first.message
    assert replayed.tool_calls[0]["extra_content"] == signature


def test_gateway_validates_constructor_arguments(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        make_gateway(tmp_path, mode="bogus")
    with pytest.raises(ValueError):
        make_gateway(tmp_path, model="")
    with pytest.raises(ValueError):
        make_gateway(tmp_path, endpoint="")
    with pytest.raises(ValueError):
        make_gateway(tmp_path, max_attempts=0)
    live_without_backend = make_gateway(tmp_path, None, mode="live")
    with pytest.raises(ConfigurationError):
        _chat(live_without_backend)


# ---------------------------------------------------------------------------
# Gateway: retries and rate limiting
# ---------------------------------------------------------------------------


def test_retryable_errors_back_off_then_succeed(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            api_error("rate_limit", 429),
            api_error("timeout", None),
            response("ok", usage=(10, 2)),
        ]
    )
    clock = FakeClock()
    rng = random.Random(7)
    gateway = make_gateway(
        tmp_path,
        backend,
        mode="live",
        clock=clock.clock,
        sleep=clock.sleep,
        rng=rng,
        max_attempts=5,
        backoff_base_seconds=2.0,
        backoff_cap_seconds=60.0,
    )

    result = _chat(gateway)

    assert result.content == "ok"
    assert result.attempts == 3
    assert backend.call_count == 3
    expected_rng = random.Random(7)
    expected_sleeps = [expected_rng.uniform(0, 2.0), expected_rng.uniform(0, 4.0)]
    assert clock.sleeps == pytest.approx(expected_sleeps)
    assert len(gateway.calls) == 1
    assert gateway.calls[0].attempts == 3
    assert gateway.calls[0].status == "ok"
    assert len(list((tmp_path / "cache").rglob("*.json"))) == 1


def test_retry_after_header_is_honored_and_capped(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            api_error("rate_limit", 429, retry_after=7.5),
            api_error("rate_limit", 429, retry_after=500.0),
            response("ok"),
        ]
    )
    clock = FakeClock()
    gateway = make_gateway(
        tmp_path,
        backend,
        mode="live",
        clock=clock.clock,
        sleep=clock.sleep,
        max_attempts=5,
        backoff_cap_seconds=60.0,
    )
    result = _chat(gateway)
    assert result.attempts == 3
    assert clock.sleeps == [7.5, 60.0]


@pytest.mark.parametrize(
    "category, status",
    [("auth", 401), ("auth", 403), ("bad_request", 400)],
)
def test_non_retryable_errors_fail_immediately(tmp_path: Path, category: str, status: int) -> None:
    backend = FakeBackend([api_error(category, status, retryable=False), response("never used")])
    clock = FakeClock()
    gateway = make_gateway(tmp_path, backend, mode="live", sleep=clock.sleep, max_attempts=5)

    with pytest.raises(LLMAPIError) as excinfo:
        _chat(gateway)

    error = excinfo.value
    assert error.category == category
    assert error.status_code == status
    assert error.retryable is False
    assert error.attempts == 1
    assert backend.call_count == 1
    assert clock.sleeps == []
    assert len(gateway.calls) == 1
    record = gateway.calls[0]
    assert record.status == "error"
    assert record.source == "live"
    assert record.attempts == 1
    assert record.error is not None
    assert record.error["category"] == category
    assert record.error["status_code"] == status
    # Failed calls never produce cache entries.
    assert list((tmp_path / "cache").rglob("*.json")) == []


def test_retries_stop_after_max_attempts(tmp_path: Path) -> None:
    backend = FakeBackend([api_error("server", 503) for _ in range(5)])
    clock = FakeClock()
    gateway = make_gateway(
        tmp_path,
        backend,
        mode="live",
        sleep=clock.sleep,
        max_attempts=5,
        backoff_base_seconds=1.0,
        backoff_cap_seconds=2.0,
    )
    with pytest.raises(LLMAPIError) as excinfo:
        _chat(gateway)
    assert excinfo.value.category == "server"
    assert excinfo.value.status_code == 503
    assert excinfo.value.attempts == 5
    assert backend.call_count == 5
    assert len(clock.sleeps) == 4
    assert all(0.0 <= value <= 2.0 for value in clock.sleeps)
    assert gateway.calls[0].attempts == 5
    assert gateway.calls[0].status == "error"


def test_rate_limiter_waits_before_each_live_attempt_only(tmp_path: Path) -> None:
    limiter = NoLimit()
    backend = FakeBackend(
        [api_error("server", 500), response("first", usage=(1, 1)), response("second")]
    )
    gateway = make_gateway(
        tmp_path,
        backend,
        mode="live",
        rate_limiter=limiter,
        sleep=lambda _: None,
        backoff_base_seconds=0.0,
    )
    _chat(gateway)  # 2 live attempts (1 retry)
    _chat(gateway)  # cache hit: no wait
    _chat(gateway, slot="trial-1")  # 1 live attempt
    assert limiter.waits == 3
    assert backend.call_count == 3


# ---------------------------------------------------------------------------
# OpenAI-compatible backend
# ---------------------------------------------------------------------------


def _sdk_completion(
    *,
    content: str | None = "hi",
    tool_calls: list[dict[str, Any]] | None = None,
    message_extra: dict[str, Any] | None = None,
    usage: dict[str, int] | None = None,
) -> ChatCompletion:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    if message_extra:
        message.update(message_extra)
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": "gemini-test-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                    "message": message,
                }
            ],
            "usage": usage
            or {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
        }
    )


class _FakeCompletions:
    def __init__(self, result: Any = None, exc: BaseException | None = None) -> None:
        self.result = result
        self.exc = exc
        self.kwargs: dict[str, Any] | None = None

    def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.exc is not None:
            raise self.exc
        return self.result


class _FakeOpenAIClient:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.chat = SimpleNamespace(completions=completions)
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _request(**overrides: Any) -> dict[str, Any]:
    inputs: dict[str, Any] = {
        "endpoint": "http://fake.invalid/v1",
        "model": "gemini-test-model",
        "messages": MESSAGES,
        "tools": [TOOL],
        "tool_choice": "auto",
        "params": {"temperature": 0.0, "max_completion_tokens": 256},
        "purpose": "agent",
        "sample_slot": "trial-0",
    }
    inputs.update(overrides)
    return build_request(**inputs)


def test_normalize_sdk_message_preserves_provider_extras() -> None:
    signature = {"google": {"thought_signature": "sig-abc"}}
    completion = _sdk_completion(
        content=None,
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "lookup_order",
                    "arguments": '{"order_id": "O-1001"}',
                    "extra_content": {"google": {"thought_signature": "fn-sig"}},
                },
                "extra_content": signature,
            }
        ],
        message_extra={"extra_content": {"google": {"thought_signature": "msg-sig"}}},
    )
    normalized = normalize_sdk_message(completion.choices[0].message)
    assert normalized["role"] == "assistant"
    assert normalized["content"] is None
    assert normalized["extra_content"] == {"google": {"thought_signature": "msg-sig"}}
    call = normalized["tool_calls"][0]
    assert call["id"] == "call_1"
    assert call["type"] == "function"
    assert call["function"]["name"] == "lookup_order"
    assert call["function"]["arguments"] == '{"order_id": "O-1001"}'
    assert call["function"]["extra_content"] == {"google": {"thought_signature": "fn-sig"}}
    assert call["extra_content"] == signature
    # Must survive the JSON round-trip used by the cache.
    round_tripped = json.loads(json.dumps(normalized))
    assert round_tripped == normalized


def test_normalize_sdk_message_without_tool_calls_has_no_tool_calls_key() -> None:
    completion = _sdk_completion(content="Hello")
    normalized = normalize_sdk_message(completion.choices[0].message)
    assert normalized == {"role": "assistant", "content": "Hello"}


def test_openai_backend_sends_request_and_normalizes_response() -> None:
    signature = {"google": {"thought_signature": "sig-abc"}}
    completion = _sdk_completion(
        content=None,
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup_order", "arguments": '{"order_id": "O-1001"}'},
                "extra_content": signature,
            }
        ],
    )
    completions = _FakeCompletions(result=completion)
    client = _FakeOpenAIClient(completions)
    backend = OpenAIBackend(client=client)
    request = _request()
    snapshot = json.loads(json.dumps(request))

    out = backend.complete(request)

    assert completions.kwargs is not None
    kwargs = completions.kwargs
    assert kwargs["model"] == "gemini-test-model"
    assert kwargs["messages"] == MESSAGES
    assert kwargs["tools"] == [TOOL]
    assert kwargs["tool_choice"] == "auto"
    assert kwargs["temperature"] == 0.0
    assert kwargs["max_completion_tokens"] == 256
    for forbidden in ("stream", "purpose", "sample_slot", "cache_version", "endpoint"):
        assert forbidden not in kwargs
    assert request == snapshot  # backend never mutates the canonical request
    assert out.finish_reason == "tool_calls"
    assert out.usage.prompt_tokens == 11
    assert out.usage.completion_tokens == 4
    assert out.usage.total_tokens == 15
    assert out.provider_model == "gemini-test-model"
    assert out.message["tool_calls"][0]["extra_content"] == signature

    backend.close()
    assert client.closed is True


def test_openai_backend_omits_tools_when_there_are_none() -> None:
    completions = _FakeCompletions(result=_sdk_completion(content="Hello"))
    backend = OpenAIBackend(client=_FakeOpenAIClient(completions))
    out = backend.complete(_request(tools=None, tool_choice=None, params={}))
    assert out.message == {"role": "assistant", "content": "Hello"}
    assert "tools" not in completions.kwargs
    assert "tool_choice" not in completions.kwargs
    assert completions.kwargs["model"] == "gemini-test-model"


def test_openai_backend_requires_api_key_without_a_client() -> None:
    with pytest.raises(ConfigurationError):
        OpenAIBackend(api_key=None, base_url="http://fake.invalid/v1")
    with pytest.raises(ConfigurationError):
        OpenAIBackend(api_key="", base_url="http://fake.invalid/v1")


def test_openai_backend_maps_sdk_errors_to_taxonomy() -> None:
    http_request = httpx2.Request("POST", "http://fake.invalid/v1/chat/completions")
    http_response = httpx2.Response(429, request=http_request, headers={"retry-after": "3"})
    sdk_error = openai.RateLimitError(
        "rate limited",
        response=http_response,
        body={"error": {"message": "quota exceeded for project"}},
    )
    completions = _FakeCompletions(exc=sdk_error)
    backend = OpenAIBackend(client=_FakeOpenAIClient(completions))

    with pytest.raises(LLMAPIError) as excinfo:
        backend.complete(_request())

    error = excinfo.value
    assert error.category == "rate_limit"
    assert error.status_code == 429
    assert error.retryable is True
    assert error.retry_after == 3.0
    assert error.attempts == 1
    assert "quota exceeded" in str(error)


def test_openai_backend_does_not_swallow_programming_errors() -> None:
    backend = OpenAIBackend(client=_FakeOpenAIClient(_FakeCompletions(exc=TypeError("caller bug"))))
    with pytest.raises(TypeError, match="caller bug"):
        backend.complete(_request())


def test_openai_backend_rejects_response_without_choices() -> None:
    fake_response = SimpleNamespace(choices=[], usage=None, model="m")
    backend = OpenAIBackend(client=_FakeOpenAIClient(_FakeCompletions(result=fake_response)))
    with pytest.raises(LLMAPIError) as excinfo:
        backend.complete(_request())
    assert excinfo.value.category == "unknown"
    assert excinfo.value.retryable is False
    assert "no choices" in str(excinfo.value)


@pytest.mark.parametrize(
    "status, category, retryable",
    [
        (400, "bad_request", False),
        (401, "auth", False),
        (403, "auth", False),
        (404, "bad_request", False),
        (408, "timeout", True),
        (409, "bad_request", False),
        (422, "bad_request", False),
        (429, "rate_limit", True),
        (500, "server", True),
        (502, "server", True),
        (503, "server", True),
    ],
)
def test_map_sdk_exception_status_taxonomy(status: int, category: str, retryable: bool) -> None:
    http_request = httpx2.Request("POST", "http://fake.invalid/v1/chat/completions")
    http_response = httpx2.Response(status, request=http_request)
    error = map_sdk_exception(
        openai.APIStatusError(
            "boom", response=http_response, body={"error": {"message": "detail text"}}
        )
    )
    assert error.status_code == status
    assert error.category == category
    assert error.retryable is retryable
    assert error.attempts == 1
    assert "detail text" in str(error)


def test_map_sdk_exception_timeout_and_connection() -> None:
    http_request = httpx2.Request("POST", "http://fake.invalid/v1/chat/completions")
    timeout = map_sdk_exception(openai.APITimeoutError(request=http_request))
    assert timeout.category == "timeout"
    assert timeout.retryable is True
    connection = map_sdk_exception(openai.APIConnectionError(request=http_request))
    assert connection.category == "network"
    assert connection.retryable is True
    unknown = map_sdk_exception(RuntimeError("weird"))
    assert unknown.category == "unknown"
    assert unknown.retryable is False


def test_retry_after_parsing_supports_ms_header_and_http_date() -> None:
    http_request = httpx2.Request("POST", "http://fake.invalid/v1/chat/completions")
    ms_response = httpx2.Response(
        429, request=http_request, headers={"retry-after-ms": "1500", "retry-after": "9"}
    )
    ms_error = map_sdk_exception(openai.RateLimitError("slow", response=ms_response, body=None))
    assert ms_error.retry_after == 1.5

    future = datetime.now(timezone.utc) + timedelta(seconds=30)
    date_response = httpx2.Response(
        429, request=http_request, headers={"retry-after": format_datetime(future, usegmt=True)}
    )
    date_error = map_sdk_exception(openai.RateLimitError("slow", response=date_response, body=None))
    assert date_error.retry_after is not None
    assert 20.0 <= date_error.retry_after <= 31.0

    past = datetime.now(timezone.utc) - timedelta(seconds=30)
    past_response = httpx2.Response(
        429, request=http_request, headers={"retry-after": format_datetime(past, usegmt=True)}
    )
    past_error = map_sdk_exception(openai.RateLimitError("slow", response=past_response, body=None))
    assert past_error.retry_after == 0.0
