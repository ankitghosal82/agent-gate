from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import BaseModel

from agent_gate.canonical import (
    canonical_json,
    canonicalize,
    hash_value,
    normalize_endpoint,
    sha256_hex,
    utc_now_iso,
)


class _Point(BaseModel):
    x: int
    y: int


def test_canonical_json_sorts_keys_and_preserves_list_order() -> None:
    assert canonical_json({"b": 1, "a": [2, 1]}) == '{"a":[2,1],"b":1}'
    assert canonical_json({"a": [1, 2]}) != canonical_json({"a": [2, 1]})


def test_canonical_json_is_independent_of_mapping_order() -> None:
    left = {"outer": {"b": 2, "a": 1}, "list": [{"y": 1, "x": 2}]}
    right = {"list": [{"x": 2, "y": 1}], "outer": {"a": 1, "b": 2}}
    assert canonical_json(left) == canonical_json(right)
    assert hash_value(left) == hash_value(right)


def test_canonicalize_handles_models_tuples_and_unicode() -> None:
    assert canonicalize((_Point(x=1, y=2),)) == [{"x": 1, "y": 2}]
    assert canonical_json({"name": "café"}) == '{"name":"café"}'
    assert "caf\\u00e9" not in canonical_json({"name": "café"})


def test_canonical_json_rejects_unsupported_values_and_non_string_keys() -> None:
    with pytest.raises(TypeError):
        canonical_json({"when": datetime(2026, 1, 1)})
    with pytest.raises(TypeError):
        canonical_json({1: "one"})


def test_sha256_hex_matches_known_value() -> None:
    assert sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_normalize_endpoint_trims_whitespace_and_trailing_slashes() -> None:
    assert normalize_endpoint(" https://example.test/v1beta/openai/ ") == "https://example.test/v1beta/openai"
    assert normalize_endpoint("https://example.test/v1///") == "https://example.test/v1"


def test_utc_now_iso_formats_naive_as_utc() -> None:
    naive = datetime(2026, 6, 15, 12, 0, 0)
    aware = datetime(2026, 6, 15, 14, 0, 0, tzinfo=timezone.utc)
    assert utc_now_iso(naive) == "2026-06-15T12:00:00Z"
    assert utc_now_iso(aware) == "2026-06-15T14:00:00Z"
