"""YAML suite loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import ValidationError

from agent_gate.canonical import hash_value
from agent_gate.config import format_validation_error
from agent_gate.models import Suite


class SuiteError(ValueError):
    """Invalid or unreadable eval suite."""


@dataclass(frozen=True)
class LoadedSuite:
    suite: Suite
    path: Path
    sha256: str


def load_suite(path: Path) -> LoadedSuite:
    if not path.is_file():
        raise SuiteError(f"suite file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise SuiteError(f"could not read {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise SuiteError(f"{path}: top level must be a mapping with a 'cases' list")
    try:
        suite = Suite.model_validate(raw)
    except ValidationError as exc:
        raise SuiteError(format_validation_error(exc, str(path))) from exc
    return LoadedSuite(suite=suite, path=path, sha256=hash_value(suite.model_dump(mode="json")))
