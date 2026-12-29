"""Canonical request keys and the JSON-file record/replay cache."""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent_gate.canonical import canonical_json, canonicalize, normalize_endpoint, sha256_hex
from agent_gate.models import TokenUsage

CACHE_VERSION = 1
_RESERVED_PARAMS = {"model", "messages", "tools", "tool_choice", "stream"}


class CacheMissError(RuntimeError):
    """Replay needed a model response but no valid cache entry existed."""

    def __init__(
        self,
        message: str,
        *,
        key: str | None = None,
        reason: str = "missing",
        purpose: str | None = None,
        model: str | None = None,
    ) -> None:
        super().__init__(message)
        self.key = key
        self.reason = reason
        self.purpose = purpose
        self.model = model

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"type": "cache_miss", "reason": self.reason, "message": str(self)}
        if self.key is not None:
            result["cache_key"] = self.key
        if self.purpose is not None:
            result["purpose"] = self.purpose
        if self.model is not None:
            result["model"] = self.model
        return result


def build_request(
    *,
    endpoint: str,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
    tool_choice: Any,
    params: Mapping[str, Any] | None,
    purpose: str,
    sample_slot: str,
) -> dict[str, Any]:
    """Build the exact canonical request that is both hashed and sent to the model."""
    if not purpose or not isinstance(purpose, str):
        raise ValueError("purpose must be a non-empty string")
    if not sample_slot or not isinstance(sample_slot, str):
        raise ValueError("sample_slot must be a non-empty string")
    if not model:
        raise ValueError("model must be non-empty")
    if not endpoint:
        raise ValueError("endpoint must be non-empty")

    messages_c = canonicalize(list(messages))
    tools_c = canonicalize(list(tools)) if tools is not None else []
    tool_choice_c = canonicalize(tool_choice)
    params_c = canonicalize(dict(params)) if params is not None else {}

    if not isinstance(messages_c, list) or not all(isinstance(item, dict) for item in messages_c):
        raise TypeError("messages must be a sequence of objects")
    if not isinstance(tools_c, list):
        raise TypeError("tools must be a sequence")
    if not isinstance(params_c, dict):
        raise TypeError("params must be a mapping")
    reserved = _RESERVED_PARAMS.intersection(params_c)
    if reserved:
        raise ValueError(f"params cannot contain reserved request fields: {sorted(reserved)}")
    if not tools_c and tool_choice_c is not None:
        raise ValueError("tool_choice cannot be set when tools is empty")

    return {
        "cache_version": CACHE_VERSION,
        "endpoint": normalize_endpoint(endpoint),
        "model": model,
        "messages": messages_c,
        "tools": tools_c,
        "tool_choice": tool_choice_c,
        "params": params_c,
        "purpose": purpose,
        "sample_slot": sample_slot,
    }


def compute_cache_key(request: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical request JSON. Any request change produces a new key."""
    return sha256_hex(canonical_json(request))


class CacheResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: dict[str, Any]
    finish_reason: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    provider_model: str | None = None


class CacheMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recorded_at: str
    provider_model: str | None = None
    latency_ms: float = 0.0


class CacheEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cache_version: int
    key: str
    request: dict[str, Any]
    response: CacheResponse
    meta: CacheMeta


class CacheStore:
    """Writable cache plus optional read-only seed cache.

    Layout: ``<base>/<key[:2]>/<key>.json``. Writes are atomic and UTF-8 JSON.
    """

    def __init__(self, writable_dir: Path, seed_dir: Path | None = None) -> None:
        self.writable_dir = Path(writable_dir)
        self.seed_dir = Path(seed_dir) if seed_dir is not None else None

    @staticmethod
    def entry_path(base: Path, key: str) -> Path:
        return base / key[:2] / f"{key}.json"

    def lookup(
        self,
        key: str,
        *,
        strict: bool = False,
    ) -> tuple[CacheEntry, Literal["cache_hit", "seed_cache_hit"]] | None:
        """Find a valid entry. In strict (replay) mode a corrupt entry is a hard error."""
        sources: list[tuple[Path, Literal["cache_hit", "seed_cache_hit"]]] = [
            (self.writable_dir, "cache_hit")
        ]
        if self.seed_dir is not None:
            sources.append((self.seed_dir, "seed_cache_hit"))

        for base, source in sources:
            path = self.entry_path(base, key)
            if not path.is_file():
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                entry = CacheEntry.model_validate(raw)
                if entry.cache_version != CACHE_VERSION:
                    raise ValueError(f"unsupported cache_version {entry.cache_version}")
                if entry.key != key:
                    raise ValueError("entry key does not match its filename")
                if compute_cache_key(entry.request) != key:
                    raise ValueError("stored request does not hash to this key")
                return entry, source
            except (OSError, json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
                message = f"corrupt cache entry {path}: {type(exc).__name__}: {exc}"
                if strict:
                    raise CacheMissError(message, key=key, reason="corrupt_cache") from exc
                warnings.warn(message, RuntimeWarning, stacklevel=2)
        return None

    def write(self, entry: CacheEntry) -> Path:
        path = self.entry_path(self.writable_dir, entry.key)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            entry.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=f"{entry.key[:8]}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return path
