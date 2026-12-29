"""AgentAdapter implementation for the demo support agent."""

from __future__ import annotations

from agent_gate.models import AgentResult, EvalCase, TrialContext
from support_agent.agent import run_agent


class SupportAgentAdapter:
    name = "support_agent"

    def run(self, case: EvalCase, ctx: TrialContext) -> AgentResult:
        return run_agent(case, ctx)
