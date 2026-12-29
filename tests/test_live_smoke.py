"""Optional live smoke test (one real model call). Skipped unless AGENT_GATE_LIVE_TESTS=1."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from agent_gate.cache import CacheStore
from agent_gate.config import RuntimeSettings
from agent_gate.llm import LLMGateway, OpenAIBackend

REPO_ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    os.environ.get("AGENT_GATE_LIVE_TESTS") != "1",
    reason="set AGENT_GATE_LIVE_TESTS=1 to run the live model smoke test",
)


def test_live_chat_smoke(tmp_path: Path) -> None:
    load_dotenv(REPO_ROOT / ".env", override=False)
    settings = RuntimeSettings.from_env(require_api_key=True)
    backend = OpenAIBackend(
        api_key=settings.api_key,
        base_url=settings.base_url,
        timeout_seconds=60.0,
    )
    gateway = LLMGateway(
        endpoint=settings.base_url,
        model=settings.model,
        cache=CacheStore(tmp_path / "cache"),
        mode="live",
        backend=backend,
        rpm=settings.rpm,
    )
    try:
        reply = gateway.chat(
            purpose="smoke",
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            params={"temperature": 0.0},
            sample_slot="smoke-0",
        )
    finally:
        backend.close()

    assert reply.source == "live"
    assert isinstance(reply.content, str) and "OK" in reply.content
    assert reply.usage.total_tokens > 0
    assert reply.cache_key in {path.stem for path in (tmp_path / "cache").rglob("*.json")}
