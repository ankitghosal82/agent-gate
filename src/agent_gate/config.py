"""Evaluation config loading and environment resolution (no secrets in config files)."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from agent_gate.canonical import hash_value


class ConfigError(ValueError):
    """Invalid or missing configuration/environment."""


def format_validation_error(exc: ValidationError, source: str) -> str:
    parts: list[str] = []
    for error in exc.errors()[:8]:
        location = ".".join(str(item) for item in error.get("loc", ()))
        message = error.get("msg", "invalid value")
        parts.append(f"{location}: {message}" if location else message)
    if len(exc.errors()) > 8:
        parts.append(f"... and {len(exc.errors()) - 8} more")
    return f"{source}: " + "; ".join(parts)


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LLMConfig(_ConfigModel):
    max_attempts: int = Field(default=5, ge=1)
    timeout_seconds: float = Field(default=60.0, gt=0)
    backoff_base_seconds: float = Field(default=2.0, ge=0)
    backoff_cap_seconds: float = Field(default=60.0, gt=0)

    @model_validator(mode="after")
    def _cap_covers_base(self) -> "LLMConfig":
        if self.backoff_cap_seconds < self.backoff_base_seconds:
            raise ValueError("backoff_cap_seconds must be >= backoff_base_seconds")
        return self


class PricingConfig(_ConfigModel):
    input_per_million_usd: float = Field(default=0.0, ge=0)
    output_per_million_usd: float = Field(default=0.0, ge=0)
    note: str = "free tier / configured price"


class CacheConfig(_ConfigModel):
    dir: str = Field(default=".agent-gate/cache", min_length=1)
    seed_dir: str = Field(default="seed_cache", min_length=1)


class RunConfig(_ConfigModel):
    schema_version: Literal[1] = 1
    adapter: str
    trials: int = Field(default=1, ge=1)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    pricing: PricingConfig = Field(default_factory=PricingConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)

    @field_validator("adapter")
    @classmethod
    def _validate_adapter_ref(cls, value: str) -> str:
        module, sep, attr = value.partition(":")
        if not sep or not module or not attr:
            raise ValueError("adapter must look like 'package.module:ClassName'")
        if not all(part.isidentifier() for part in module.split(".")):
            raise ValueError("adapter module path is not a valid dotted Python name")
        if not attr.isidentifier():
            raise ValueError("adapter attribute is not a valid Python identifier")
        return value


def config_hash(config: RunConfig) -> str:
    return hash_value(config.model_dump(mode="json"))


def load_run_config(path: Path) -> RunConfig:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"could not read {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    try:
        return RunConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(format_validation_error(exc, str(path))) from exc


@dataclass(frozen=True)
class RuntimeSettings:
    """Resolved non-secret model settings. The API key is hidden from repr."""

    base_url: str
    model: str
    rpm: float
    api_key: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(
        cls,
        *,
        require_api_key: bool,
        env: Mapping[str, str] | None = None,
    ) -> "RuntimeSettings":
        env = os.environ if env is None else env
        base_url = (env.get("LLM_BASE_URL") or "").strip()
        model = (env.get("LLM_AGENT_MODEL") or "").strip()
        if not base_url:
            raise ConfigError("LLM_BASE_URL is not set; copy .env.example to .env and fill it in")
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ConfigError("LLM_BASE_URL must be an http(s) URL")
        if not model:
            raise ConfigError("LLM_AGENT_MODEL is not set; copy .env.example to .env and fill it in")

        rpm_raw = (env.get("LLM_RPM") or "10").strip()
        try:
            rpm = float(rpm_raw)
        except ValueError as exc:
            raise ConfigError(f"LLM_RPM must be a positive number, got {rpm_raw!r}") from exc
        if not math.isfinite(rpm) or rpm <= 0:
            raise ConfigError(f"LLM_RPM must be a positive number, got {rpm_raw!r}")

        api_key = (env.get("LLM_API_KEY") or "").strip() or None
        if require_api_key:
            if not api_key or api_key.lower().startswith("replace-with"):
                raise ConfigError(
                    "LLM_API_KEY is not set; put a real key in local .env (never commit it) "
                    "or run with --cache-mode replay"
                )
        return cls(base_url=base_url, model=model, rpm=rpm, api_key=api_key)
