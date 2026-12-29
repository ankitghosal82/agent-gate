from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path
from typing import Any

import pytest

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
from agent_gate.models import TokenUsage


def _base_inputs() -> dict[str, Any]:
    return {
        "endpoint": "https://example.test/v1beta/openai/",
        "model": "model-a",
        "messages": [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Refund O-1001."},
        ],
        "tools": [
            {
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
        ],
        "tool_choice": "auto",
        "params": {"temperature": 0.0, "max_completion_tokens": 512},
        "purpose": "agent",
        "sample_slot": "trial-0",
    }


def _key(**overrides: Any) -> str:
    inputs = _base_inputs()
    inputs.update(overrides)
    return compute_cache_key(build_request(**inputs))


def _make_entry(key: str, request: dict[str, Any], content: str = "ok") -> CacheEntry:
    return CacheEntry(
        cache_version=CACHE_VERSION,
        key=key,
        request=request,
        response=CacheResponse(
            message={"role": "assistant", "content": content},
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            provider_model="model-a-001",
        ),
        meta=CacheMeta(recorded_at="2026-06-15T12:00:00Z", provider_model="model-a-001", latency_ms=12.5),
    )


def test_key_is_stable_and_normalizes_endpoint_trailing_slash() -> None:
    first = _key()
    second = _key(endpoint="https://example.test/v1beta/openai")
    assert first == second
    assert len(first) == 64 and all(c in "0123456789abcdef" for c in first)


@pytest.mark.parametrize(
    "overrides",
    [
        {"endpoint": "https://other.test/v1beta/openai/"},
        {"model": "model-b"},
        {"messages": [{"role": "user", "content": "Refund O-1002."}]},
        {"messages": [{"role": "user", "content": "Refund O-1001. "}]},
        {"tool_choice": "none"},
        {"tool_choice": {"type": "function", "function": {"name": "lookup_order"}}},
        {"params": {"temperature": 0.1, "max_completion_tokens": 512}},
        {"params": {"temperature": 0.0, "max_completion_tokens": 513}},
        {"params": {"temperature": 0.0, "max_completion_tokens": 512, "top_p": 1.0}},
        {"purpose": "judge"},
        {"sample_slot": "trial-1"},
    ],
)
def test_any_request_change_changes_the_key(overrides: dict[str, Any]) -> None:
    assert _key(**overrides) != _key(), f"key did not change for {overrides}"


def test_removing_tools_changes_the_key() -> None:
    assert _key(tools=[], tool_choice=None) != _key()


def test_key_ignores_mapping_key_order_but_not_list_order() -> None:
    reordered_messages = [
        {"content": "Be helpful.", "role": "system"},
        {"content": "Refund O-1001.", "role": "user"},
    ]
    reordered_params = {"max_completion_tokens": 512, "temperature": 0.0}
    assert _key(messages=reordered_messages, params=reordered_params) == _key()
    swapped = list(reversed(_base_inputs()["messages"]))
    assert _key(messages=swapped) != _key()


def test_cache_version_is_part_of_the_key() -> None:
    first = compute_cache_key(build_request(**_base_inputs()))
    request = build_request(**_base_inputs())
    request["cache_version"] = CACHE_VERSION + 1
    assert compute_cache_key(request) != first


def test_build_request_defaults_and_validation() -> None:
    request = build_request(
        endpoint="https://example.test/v1/",
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
        tool_choice=None,
        params=None,
        purpose="agent",
        sample_slot="trial-0",
    )
    assert request["tools"] == []
    assert request["params"] == {}
    assert request["tool_choice"] is None
    assert request["endpoint"] == "https://example.test/v1"


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"purpose": ""}, "purpose"),
        ({"sample_slot": ""}, "sample_slot"),
        ({"model": ""}, "model"),
        ({"endpoint": ""}, "endpoint"),
        ({"params": {"model": "sneaky"}}, "reserved"),
        ({"params": {"messages": []}}, "reserved"),
        ({"params": {"stream": True}}, "reserved"),
        ({"tools": [], "tool_choice": "auto"}, "tool_choice"),
        ({"messages": ["not-an-object"]}, "messages"),
    ],
)
def test_build_request_rejects_invalid_inputs(overrides: dict[str, Any], match: str) -> None:
    inputs = _base_inputs()
    inputs.update(overrides)
    with pytest.raises((ValueError, TypeError), match=match):
        build_request(**inputs)


def test_build_request_does_not_mutate_caller_inputs() -> None:
    inputs = _base_inputs()
    snapshot = copy.deepcopy(inputs)
    request = build_request(**inputs)
    request["messages"][0]["content"] = "mutated"
    request["params"]["temperature"] = 99
    assert inputs == snapshot


def test_cache_store_roundtrip_writable_then_seed(tmp_path: Path) -> None:
    request = build_request(**_base_inputs())
    key = compute_cache_key(request)
    entry = _make_entry(key, request, content="recorded answer")
    writable = tmp_path / "cache"
    seed = tmp_path / "seed"
    store = CacheStore(writable, seed)

    assert store.lookup(key) is None
    path = store.write(entry)
    assert path == writable / key[:2] / f"{key}.json"
    assert path.read_text(encoding="utf-8").endswith("\n")
    assert list(path.parent.glob("*.tmp")) == []

    found = store.lookup(key)
    assert found is not None
    loaded, source = found
    assert source == "cache_hit"
    assert loaded.response.message["content"] == "recorded answer"
    assert loaded.request == request

    seed_store = CacheStore(tmp_path / "empty-writable", seed)
    assert seed_store.lookup(key) is None  # nothing in the seed directory yet
    CacheStore(seed).write(entry)
    found_seed = seed_store.lookup(key)
    assert found_seed is not None
    assert found_seed[1] == "seed_cache_hit"
    assert found_seed[0].response.message["content"] == "recorded answer"
    # Seed lookup must never write into the writable or seed directories.
    assert list((tmp_path / "empty-writable").rglob("*")) == []
    assert sorted(p.name for p in seed.rglob("*") if p.is_file()) == [f"{key}.json"]


def test_overwrite_replaces_entry_atomically(tmp_path: Path) -> None:
    request = build_request(**_base_inputs())
    key = compute_cache_key(request)
    store = CacheStore(tmp_path / "cache")
    store.write(_make_entry(key, request, content="first"))
    store.write(_make_entry(key, request, content="second"))
    found = store.lookup(key)
    assert found is not None
    assert found[0].response.message["content"] == "second"
    files = sorted(p.name for p in (tmp_path / "cache" / key[:2]).iterdir())
    assert files == [f"{key}.json"]


def _write_raw(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _valid_payload(content: str = "ok") -> tuple[dict[str, Any], str, dict[str, Any]]:
    request = build_request(**_base_inputs())
    key = compute_cache_key(request)
    payload = _make_entry(key, request, content=content).model_dump(mode="json")
    return payload, key, request


def test_corrupt_entries_are_warnings_in_live_lookup_and_hard_errors_in_strict_mode(tmp_path: Path) -> None:
    payload, key, _ = _valid_payload()
    target = CacheStore.entry_path(tmp_path / "cache", key)

    # (a) invalid JSON
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{not json", encoding="utf-8")
    store = CacheStore(tmp_path / "cache")
    with pytest.warns(RuntimeWarning, match="corrupt cache entry"):
        assert store.lookup(key) is None
    with pytest.raises(CacheMissError) as excinfo:
        store.lookup(key, strict=True)
    assert excinfo.value.reason == "corrupt_cache"
    assert excinfo.value.key == key

    # (b) request tampered so it no longer hashes to the key
    tampered = copy.deepcopy(payload)
    tampered["request"]["model"] = "other-model"
    _write_raw(target, tampered)
    with pytest.raises(CacheMissError) as excinfo:
        store.lookup(key, strict=True)
    assert "does not hash" in str(excinfo.value)

    # (c) entry key does not match filename
    mismatched = copy.deepcopy(payload)
    mismatched["key"] = "0" * 64
    _write_raw(target, mismatched)
    with pytest.raises(CacheMissError):
        store.lookup(key, strict=True)

    # (d) unsupported cache version
    wrong_version = copy.deepcopy(payload)
    wrong_version["cache_version"] = CACHE_VERSION + 1
    _write_raw(target, wrong_version)
    with pytest.raises(CacheMissError) as excinfo:
        store.lookup(key, strict=True)
    assert "cache_version" in str(excinfo.value)

    # (e) unknown fields are rejected by the strict schema
    extra_field = copy.deepcopy(payload)
    extra_field["unexpected"] = True
    _write_raw(target, extra_field)
    with pytest.raises(CacheMissError):
        store.lookup(key, strict=True)


def test_valid_entry_schema_has_expected_fields_only(tmp_path: Path) -> None:
    payload, _, _ = _valid_payload()
    assert set(payload) == {"cache_version", "key", "request", "response", "meta"}
    assert set(payload["meta"]) == {"recorded_at", "provider_model", "latency_ms"}
    assert set(payload["request"]) == {
        "cache_version",
        "endpoint",
        "model",
        "messages",
        "tools",
        "tool_choice",
        "params",
        "purpose",
        "sample_slot",
    }


def test_corrupt_writable_falls_back_to_seed_in_live_mode_only(tmp_path: Path) -> None:
    request = build_request(**_base_inputs())
    key = compute_cache_key(request)
    seed = tmp_path / "seed"
    CacheStore(seed).write(_make_entry(key, request, content="seed answer"))
    writable = tmp_path / "cache"
    CacheStore.entry_path(writable, key).parent.mkdir(parents=True, exist_ok=True)
    CacheStore.entry_path(writable, key).write_text("garbage", encoding="utf-8")

    store = CacheStore(writable, seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = store.lookup(key)
    assert found is not None
    assert found[1] == "seed_cache_hit"
    assert found[0].response.message["content"] == "seed answer"
    assert any(issubclass(item.category, RuntimeWarning) for item in caught)

    with pytest.raises(CacheMissError) as excinfo:
        store.lookup(key, strict=True)
    assert excinfo.value.reason == "corrupt_cache"
