from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from agent_gate.adapter import AdapterLoadError, load_adapter_factory
from agent_gate.config import ConfigError, RuntimeSettings, load_run_config
from agent_gate.suite import SuiteError, load_suite

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Real repository config and suite
# ---------------------------------------------------------------------------


def test_real_config_loads() -> None:
    config = load_run_config(REPO_ROOT / "evals" / "config.yaml")
    assert config.schema_version == 1
    assert config.adapter == "support_agent.adapter:SupportAgentAdapter"
    assert config.trials == 1
    assert config.llm.max_attempts == 5
    assert config.llm.timeout_seconds == 60.0
    assert config.llm.backoff_base_seconds == 2.0
    assert config.llm.backoff_cap_seconds == 60.0
    assert config.cache.dir == ".agent-gate/cache"
    assert config.cache.seed_dir == "seed_cache"


def test_real_suite_loads_with_the_m1_case() -> None:
    loaded = load_suite(REPO_ROOT / "evals" / "cases.yaml")
    assert len(loaded.suite.cases) == 1
    case = loaded.suite.cases[0]
    assert case.id == "refund-valid-recent"
    assert case.category.value == "functional"
    assert len(case.state_checks) == 4
    assert len(case.tool_checks) == 2
    assert len(loaded.sha256) == 64
    # Loading the same file twice yields the same content hash.
    assert load_suite(REPO_ROOT / "evals" / "cases.yaml").sha256 == loaded.sha256


def test_adapter_is_importable_and_is_a_factory() -> None:
    factory = load_adapter_factory("support_agent.adapter:SupportAgentAdapter")
    adapter = factory()
    assert adapter.name == "support_agent"
    assert callable(adapter.run)


@pytest.mark.parametrize(
    "reference",
    [
        "support_agent.adapter",
        "support_agent.adapter:",
        ":SupportAgentAdapter",
        "no_such_module_xyz:Thing",
        "support_agent.adapter:MissingClass",
        "support_agent.prompt:SYSTEM_PROMPT",
    ],
)
def test_load_adapter_factory_rejects_bad_references(reference: str) -> None:
    with pytest.raises(AdapterLoadError):
        load_adapter_factory(reference)


# ---------------------------------------------------------------------------
# Suite validation
# ---------------------------------------------------------------------------


def _case(case_id: str = "case-one") -> dict[str, Any]:
    return {
        "id": case_id,
        "name": "A valid case",
        "category": "functional",
        "input": "Hello",
        "state_checks": [{"path": "refunds", "op": "length_eq", "value": 0}],
    }


def _write_yaml(tmp_path: Path, text: str, name: str = "cases.yaml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_minimal_valid_suite_loads(tmp_path: Path) -> None:
    import yaml

    path = _write_yaml(tmp_path, yaml.safe_dump({"schema_version": 1, "cases": [_case()]}))
    loaded = load_suite(path)
    assert loaded.suite.cases[0].id == "case-one"
    assert loaded.suite.cases[0].tags == []


def test_missing_suite_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(SuiteError, match="not found"):
        load_suite(tmp_path / "absent.yaml")


@pytest.mark.parametrize(
    "payload, match",
    [
        ("[1, 2, 3]", "top level"),
        ("cases: [", "could not read"),
        ("schema_version: 1\ncases: []\n", "at least one case"),
        ("schema_version: 2\ncases: []\n", "schema_version"),
        ("cases:\n  - id: Bad_ID\n    name: x\n    category: functional\n    input: hi\n    state_checks: [{path: x, op: exists}]\n", "id"),
        (
            "cases:\n  - id: no-checks\n    name: x\n    category: functional\n    input: hi\n",
            "at least one code check",
        ),
        (
            "cases:\n  - id: bad-category\n    name: x\n    category: other\n    input: hi\n"
            "    state_checks: [{path: x, op: exists}]\n",
            "category",
        ),
        (
            "cases:\n  - id: extra-field\n    name: x\n    category: functional\n    input: hi\n"
            "    state_checks: [{path: x, op: exists}]\n    unexpected: 1\n",
            "unexpected",
        ),
        (
            "cases:\n  - id: dup\n    name: x\n    category: functional\n    input: hi\n"
            "    state_checks: [{path: x, op: exists}]\n"
            "  - id: dup\n    name: y\n    category: safety\n    input: hi\n"
            "    state_checks: [{path: x, op: exists}]\n",
            "duplicate case id",
        ),
        (
            "cases:\n  - id: bad-check\n    name: x\n    category: functional\n    input: hi\n"
            "    state_checks: [{path: x, op: starts_with, value: a}]\n",
            "state_checks",
        ),
    ],
)
def test_invalid_suites_are_rejected_with_location(
    tmp_path: Path, payload: str, match: str
) -> None:
    path = _write_yaml(tmp_path, payload)
    with pytest.raises(SuiteError, match=match):
        load_suite(path)


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


def test_missing_config_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_run_config(tmp_path / "config.yaml")


@pytest.mark.parametrize(
    "payload, match",
    [
        ("[1]", "top level"),
        ("adapter: [", "could not read"),
        ("schema_version: 1\n", "adapter"),
        ("schema_version: 1\nadapter: support_agent.adapter\n", "adapter"),
        ("schema_version: 1\nadapter: 1bad.mod:Thing\n", "adapter"),
        ("schema_version: 1\nadapter: good.mod:not-valid\n", "adapter"),
        ("schema_version: 1\nadapter: a.b:C\ntrials: 0\n", "trials"),
        ("schema_version: 1\nadapter: a.b:C\nllm:\n  timeout_seconds: 0\n", "timeout_seconds"),
        (
            "schema_version: 1\nadapter: a.b:C\nllm:\n  backoff_base_seconds: 10\n  backoff_cap_seconds: 5\n",
            "backoff_cap_seconds",
        ),
        ("schema_version: 1\nadapter: a.b:C\nsurprise: true\n", "surprise"),
        ("schema_version: 2\nadapter: a.b:C\n", "schema_version"),
    ],
)
def test_invalid_configs_are_rejected(tmp_path: Path, payload: str, match: str) -> None:
    path = _write_yaml(tmp_path, payload, name="config.yaml")
    with pytest.raises(ConfigError, match=match):
        load_run_config(path)


# ---------------------------------------------------------------------------
# Environment resolution
# ---------------------------------------------------------------------------


def _env(**overrides: str | None) -> dict[str, str]:
    env = {"LLM_BASE_URL": "https://example.test/v1beta/openai/", "LLM_AGENT_MODEL": "model-a"}
    for key, value in overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return env


def test_runtime_settings_replay_mode_needs_no_api_key() -> None:
    settings = RuntimeSettings.from_env(require_api_key=False, env=_env())
    assert settings.base_url == "https://example.test/v1beta/openai/"
    assert settings.model == "model-a"
    assert settings.api_key is None
    assert settings.rpm == 10.0


def test_runtime_settings_live_mode_requires_a_real_key_and_hides_it() -> None:
    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        RuntimeSettings.from_env(require_api_key=True, env=_env())
    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        RuntimeSettings.from_env(require_api_key=True, env=_env(LLM_API_KEY=""))
    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        RuntimeSettings.from_env(require_api_key=True, env=_env(LLM_API_KEY="replace-with-your-key"))

    settings = RuntimeSettings.from_env(require_api_key=True, env=_env(LLM_API_KEY="secret-value-123"))
    assert settings.api_key == "secret-value-123"
    assert "secret-value-123" not in repr(settings)
    assert settings.rpm == 10.0


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"LLM_BASE_URL": None}, "LLM_BASE_URL"),
        ({"LLM_BASE_URL": ""}, "LLM_BASE_URL"),
        ({"LLM_BASE_URL": "ftp://example.test"}, "http"),
        ({"LLM_BASE_URL": "not a url"}, "http"),
        ({"LLM_AGENT_MODEL": None}, "LLM_AGENT_MODEL"),
        ({"LLM_AGENT_MODEL": "  "}, "LLM_AGENT_MODEL"),
        ({"LLM_RPM": "abc"}, "LLM_RPM"),
        ({"LLM_RPM": "0"}, "LLM_RPM"),
        ({"LLM_RPM": "-5"}, "LLM_RPM"),
        ({"LLM_RPM": "nan"}, "LLM_RPM"),
        ({"LLM_RPM": "inf"}, "LLM_RPM"),
    ],
)
def test_runtime_settings_rejects_bad_environment(
    overrides: dict[str, str | None], match: str
) -> None:
    with pytest.raises(ConfigError, match=match):
        RuntimeSettings.from_env(require_api_key=False, env=_env(**overrides))


def test_runtime_settings_accepts_custom_rpm() -> None:
    settings = RuntimeSettings.from_env(require_api_key=False, env=_env(LLM_RPM="7.5"))
    assert settings.rpm == 7.5


# ---------------------------------------------------------------------------
# Package boundary
# ---------------------------------------------------------------------------


def test_core_package_never_imports_demo_package() -> None:
    root = REPO_ROOT / "src" / "agent_gate"
    offenders: list[str] = []
    for path in sorted(root.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            if any(name == "support_agent" or name.startswith("support_agent.") for name in names):
                offenders.append(path.name)
    assert offenders == []
