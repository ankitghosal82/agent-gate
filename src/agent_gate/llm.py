"""Model gateway: throttling, retries, cache replay/recording and OpenAI-compatible backend."""

from __future__ import annotations

import copy
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Protocol, runtime_checkable

import openai

from agent_gate.cache import (
    CACHE_VERSION,
    CacheEntry,
    CacheMeta,
    CacheMissError,
    CacheResponse,
    CacheStore,
    build_request,
    compute_cache_key,
)
from agent_gate.canonical import normalize_endpoint, utc_now_iso
from agent_gate.models import LLMCallRecord, TokenUsage

Mode = str  # "live" | "replay" | "refresh"


class ConfigurationError(RuntimeError):
    """The harness is not configured for the requested operation."""


class LLMAPIError(RuntimeError):
    """A model API/network failure, after retries if applicable."""

    def __init__(
        self,
        message: str,
        *,
        category: str,
        status_code: int | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
        attempts: int = 0,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after
        self.attempts = attempts

    def with_attempts(self, attempts: int) -> "LLMAPIError":
        return LLMAPIError(
            str(self),
            category=self.category,
            status_code=self.status_code,
            retryable=self.retryable,
            retry_after=self.retry_after,
            attempts=attempts,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "api_error",
            "category": self.category,
            "status_code": self.status_code,
            "retryable": self.retryable,
            "attempts": self.attempts,
            "message": str(self),
        }


@dataclass
class BackendResponse:
    """Normalized successful completion returned by a backend."""

    message: dict[str, Any]
    finish_reason: str | None
    usage: TokenUsage
    provider_model: str | None = None


@runtime_checkable
class ChatBackend(Protocol):
    def complete(self, request: dict[str, Any]) -> BackendResponse:
        """Send one request to the provider. Must raise LLMAPIError for API failures."""


@dataclass
class ChatResponse:
    """What an adapter sees for one model step."""

    message: dict[str, Any]
    finish_reason: str | None
    usage: TokenUsage
    provider_model: str | None
    source: str
    latency_ms: float
    attempts: int
    cache_key: str

    @property
    def content(self) -> Any:
        return self.message.get("content")

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        calls = self.message.get("tool_calls")
        return calls if isinstance(calls, list) else []


class RateLimiter:
    """Process-local minimum-interval limiter for live API attempts."""

    def __init__(
        self,
        rpm: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not math.isfinite(rpm) or rpm <= 0:
            raise ValueError("rpm must be a positive number")
        self.interval = 60.0 / rpm
        self._clock = clock
        self._sleep = sleep
        self._last_started_at: float | None = None

    def wait(self) -> None:
        now = self._clock()
        if self._last_started_at is not None:
            remaining = self.interval - (now - self._last_started_at)
            if remaining > 0:
                self._sleep(remaining)
                now = self._clock()
        self._last_started_at = now


def _extras(obj: Any) -> dict[str, Any]:
    extra = getattr(obj, "model_extra", None)
    if not isinstance(extra, dict):
        return {}
    return {key: value for key, value in extra.items() if value is not None}


def normalize_sdk_message(message: Any) -> dict[str, Any]:
    """Convert an SDK assistant message to plain JSON, preserving provider extras.

    Gemini 3 models attach thought signatures to tool calls (for example
    ``extra_content``). They must be sent back exactly as received on the next
    model step, so unknown fields are preserved on the message, each tool call
    and each tool-call function object.
    """
    content = getattr(message, "content", None)
    result: dict[str, Any] = {"role": "assistant", "content": content}

    tool_calls: list[dict[str, Any]] = []
    for call in getattr(message, "tool_calls", None) or []:
        function = getattr(call, "function", None)
        normalized: dict[str, Any] = {
            "id": getattr(call, "id", None),
            "type": getattr(call, "type", "function") or "function",
            "function": {
                "name": getattr(function, "name", None),
                "arguments": getattr(function, "arguments", None),
            },
        }
        normalized.update(_extras(call))
        function_extra = _extras(function)
        if function_extra:
            normalized["function"].update(function_extra)
        tool_calls.append(normalized)
    if tool_calls:
        result["tool_calls"] = tool_calls
    result.update(_extras(message))
    return result


def _parse_retry_after(headers: Any) -> float | None:
    if headers is None:
        return None
    try:
        milliseconds = headers.get("retry-after-ms")
    except Exception:
        return None
    if milliseconds is not None:
        try:
            value = float(milliseconds) / 1000.0
            if math.isfinite(value) and value >= 0:
                return value
        except (TypeError, ValueError):
            pass
    try:
        raw = headers.get("retry-after")
    except Exception:
        return None
    if raw is None:
        return None
    raw = str(raw).strip()
    try:
        seconds = float(raw)
        if math.isfinite(seconds):
            return max(0.0, seconds)
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(raw)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _error_detail(exc: BaseException) -> str:
    body = getattr(exc, "body", None)
    detail: str | None = None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            candidate = error.get("message") or error.get("status")
            if candidate:
                detail = str(candidate)
        elif isinstance(body.get("message"), str):
            detail = body["message"]
    elif isinstance(body, str):
        detail = body
    if not detail:
        detail = str(exc)
    detail = " ".join(detail.split())
    return detail[:500] + ("..." if len(detail) > 500 else "")


def map_sdk_exception(exc: BaseException) -> LLMAPIError:
    """Map OpenAI SDK exceptions to our retry-aware error taxonomy."""
    detail = _error_detail(exc)
    if isinstance(exc, openai.APITimeoutError):
        return LLMAPIError(f"Request timed out: {detail}", category="timeout", retryable=True, attempts=1)
    if isinstance(exc, openai.APIConnectionError):
        return LLMAPIError(f"Connection error: {detail}", category="network", retryable=True, attempts=1)
    if isinstance(exc, openai.APIStatusError):
        status = int(exc.status_code)
        response = getattr(exc, "response", None)
        retry_after = _parse_retry_after(getattr(response, "headers", None))
        if status == 429:
            category, retryable = "rate_limit", True
        elif status in {401, 403}:
            category, retryable = "auth", False
        elif status == 408:
            category, retryable = "timeout", True
        elif status >= 500:
            category, retryable = "server", True
        elif status in {400, 404, 409, 422}:
            category, retryable = "bad_request", False
        else:
            category, retryable = "unknown", False
        return LLMAPIError(
            f"HTTP {status}: {detail}",
            category=category,
            status_code=status,
            retryable=retryable,
            retry_after=retry_after,
            attempts=1,
        )
    if isinstance(exc, openai.APIError):
        return LLMAPIError(f"API error: {detail}", category="unknown", retryable=False, attempts=1)
    return LLMAPIError(f"{type(exc).__name__}: {detail}", category="unknown", retryable=False, attempts=1)


class OpenAIBackend:
    """OpenAI-compatible chat completions backend using the official Python SDK.

    SDK-level retries are disabled (``max_retries=0``); retries, pacing and caching
    are owned by LLMGateway so every attempt is observable and consistent.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 60.0,
        client: Any | None = None,
    ) -> None:
        if client is not None:
            self._client = client
        else:
            if not api_key:
                raise ConfigurationError("LLM_API_KEY is required for live calls")
            self._client = openai.OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout_seconds,
                max_retries=0,
            )

    def complete(self, request: dict[str, Any]) -> BackendResponse:
        params = dict(request["params"])
        kwargs: dict[str, Any] = dict(params)
        kwargs["model"] = request["model"]
        kwargs["messages"] = copy.deepcopy(request["messages"])
        if request["tools"]:
            kwargs["tools"] = copy.deepcopy(request["tools"])
            if request["tool_choice"] is not None:
                kwargs["tool_choice"] = copy.deepcopy(request["tool_choice"])

        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:  # SDK exceptions are mapped; anything else is not an API error.
            if isinstance(exc, openai.APIError):
                raise map_sdk_exception(exc) from exc
            raise

        choices = getattr(response, "choices", None) or []
        if not choices:
            raise LLMAPIError(
                "Provider returned a chat completion with no choices.",
                category="unknown",
                retryable=False,
                attempts=1,
            )
        choice = choices[0]
        message = getattr(choice, "message", None)
        if message is None:
            raise LLMAPIError(
                "Provider returned a chat completion without a message.",
                category="unknown",
                retryable=False,
                attempts=1,
            )

        usage_obj = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0) if usage_obj is not None else 0
        completion_tokens = (
            int(getattr(usage_obj, "completion_tokens", 0) or 0) if usage_obj is not None else 0
        )
        raw_total = getattr(usage_obj, "total_tokens", None) if usage_obj is not None else None
        total_tokens = int(raw_total) if raw_total is not None else prompt_tokens + completion_tokens
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )
        return BackendResponse(
            message=normalize_sdk_message(message),
            finish_reason=getattr(choice, "finish_reason", None),
            usage=usage,
            provider_model=getattr(response, "model", None),
        )

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            close()


class LLMGateway:
    """One trial's view of model calls: cache, pacing, retries and accounting."""

    def __init__(
        self,
        *,
        endpoint: str,
        model: str,
        cache: CacheStore,
        mode: str = "live",
        backend: ChatBackend | None = None,
        rate_limiter: RateLimiter | None = None,
        rpm: float = 10.0,
        max_attempts: int = 5,
        backoff_base_seconds: float = 2.0,
        backoff_cap_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        if mode not in {"live", "replay", "refresh"}:
            raise ValueError(f"unknown cache mode: {mode}")
        if not endpoint or not model:
            raise ValueError("endpoint and model must be non-empty")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.endpoint = normalize_endpoint(endpoint)
        self.model = model
        self.cache = cache
        self.mode = mode
        self.backend = backend
        self._clock = clock
        self._sleep = sleep
        self._max_attempts = max_attempts
        self._backoff_base_seconds = max(0.0, backoff_base_seconds)
        self._backoff_cap_seconds = max(0.0, backoff_cap_seconds)
        self._rng = rng or random.Random()
        self._rate_limiter = rate_limiter or RateLimiter(rpm, clock=clock, sleep=sleep)
        self.calls: list[LLMCallRecord] = []

    def _record(self, record: LLMCallRecord) -> None:
        self.calls.append(record)

    def _next_delay(self, attempt: int, error: LLMAPIError) -> float:
        if error.retry_after is not None:
            return min(self._backoff_cap_seconds, max(0.0, error.retry_after))
        ceiling = min(
            self._backoff_cap_seconds,
            self._backoff_base_seconds * (2 ** (attempt - 1)),
        )
        return self._rng.uniform(0.0, max(0.0, ceiling))

    def chat(
        self,
        *,
        purpose: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: Any = None,
        params: Mapping[str, Any] | None = None,
        sample_slot: str = "default",
    ) -> ChatResponse:
        """Return a model response from cache or (if allowed) a live throttled call."""
        request = build_request(
            endpoint=self.endpoint,
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            params=params,
            purpose=purpose,
            sample_slot=sample_slot,
        )
        key = compute_cache_key(request)

        if self.mode in {"live", "replay"}:
            try:
                found = self.cache.lookup(key, strict=self.mode == "replay")
            except CacheMissError as exc:
                if exc.purpose is None:
                    exc.purpose = purpose
                if exc.model is None:
                    exc.model = self.model
                self._record(
                    LLMCallRecord(
                        purpose=purpose,
                        cache_key=key,
                        source=None,
                        status="error",
                        attempts=0,
                        error=exc.to_dict(),
                    )
                )
                raise
            if found is not None:
                entry, source = found
                usage = entry.response.usage
                self._record(
                    LLMCallRecord(
                        purpose=purpose,
                        cache_key=key,
                        source=source,
                        status="ok",
                        usage=usage,
                        latency_ms=0.0,
                        attempts=0,
                        finish_reason=entry.response.finish_reason,
                    )
                )
                return ChatResponse(
                    message=copy.deepcopy(entry.response.message),
                    finish_reason=entry.response.finish_reason,
                    usage=usage,
                    provider_model=entry.response.provider_model,
                    source=source,
                    latency_ms=0.0,
                    attempts=0,
                    cache_key=key,
                )

        if self.mode == "replay":
            miss = CacheMissError(
                f"Cache miss in replay mode for purpose={purpose!r}, model={self.model!r}, "
                f"key={key[:12]}... (slot={sample_slot!r})",
                key=key,
                reason="missing",
                purpose=purpose,
                model=self.model,
            )
            self._record(
                LLMCallRecord(
                    purpose=purpose,
                    cache_key=key,
                    source=None,
                    status="error",
                    attempts=0,
                    error=miss.to_dict(),
                )
            )
            raise miss

        if self.backend is None:
            raise ConfigurationError("No live LLM backend is configured")
        return self._live_chat(request=request, key=key, purpose=purpose)

    def _live_chat(self, *, request: dict[str, Any], key: str, purpose: str) -> ChatResponse:
        assert self.backend is not None
        total_started = self._clock()
        last_error: LLMAPIError | None = None
        for attempt in range(1, self._max_attempts + 1):
            self._rate_limiter.wait()
            attempt_started = self._clock()
            try:
                backend_response = self.backend.complete(request)
            except LLMAPIError as exc:
                last_error = exc
                if exc.retryable and attempt < self._max_attempts:
                    self._sleep(self._next_delay(attempt, exc))
                    continue
                final_error = exc.with_attempts(attempt)
                self._record(
                    LLMCallRecord(
                        purpose=purpose,
                        cache_key=key,
                        source="live",
                        status="error",
                        latency_ms=max(0.0, (self._clock() - total_started) * 1000.0),
                        attempts=attempt,
                        error=final_error.to_dict(),
                    )
                )
                raise final_error from exc

            latency_ms = max(0.0, (self._clock() - attempt_started) * 1000.0)
            usage = backend_response.usage
            self._record(
                LLMCallRecord(
                    purpose=purpose,
                    cache_key=key,
                    source="live",
                    status="ok",
                    usage=usage,
                    latency_ms=latency_ms,
                    attempts=attempt,
                    finish_reason=backend_response.finish_reason,
                )
            )
            if self.mode in {"live", "refresh"}:
                recorded_at = utc_now_iso()
                entry = CacheEntry(
                    cache_version=CACHE_VERSION,
                    key=key,
                    request=request,
                    response=CacheResponse(
                        message=copy.deepcopy(backend_response.message),
                        finish_reason=backend_response.finish_reason,
                        usage=usage,
                        provider_model=backend_response.provider_model,
                    ),
                    meta=CacheMeta(
                        recorded_at=recorded_at,
                        provider_model=backend_response.provider_model,
                        latency_ms=latency_ms,
                    ),
                )
                self.cache.write(entry)
            return ChatResponse(
                message=copy.deepcopy(backend_response.message),
                finish_reason=backend_response.finish_reason,
                usage=usage,
                provider_model=backend_response.provider_model,
                source="live",
                latency_ms=latency_ms,
                attempts=attempt,
                cache_key=key,
            )

        # The loop only exits by return/raise unless max_attempts was invalid.
        raise last_error or LLMAPIError("Live call failed without an error", category="unknown")
