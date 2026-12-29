"""Tool-calling loop for the demo support agent."""

from __future__ import annotations

import copy
import json
from typing import Any

from agent_gate.models import AgentResult, EvalCase, TrialContext
from support_agent.fixtures import FakeStore
from support_agent.prompt import SYSTEM_PROMPT
from support_agent.tools import TOOL_SCHEMAS, ToolExecutor

MAX_STEPS = 8
GENERATION_PARAMS: dict[str, Any] = {
    "temperature": 0.0,
    "max_completion_tokens": 1024,
}


def run_agent(case: EvalCase, ctx: TrialContext) -> AgentResult:
    """Run up to MAX_STEPS model steps against a fresh store.

    Raises LLMAPIError / CacheMissError from ctx.llm.chat() to the runner; those are
    infrastructure failures, not agent failures.
    """
    store = FakeStore()
    tools = ToolExecutor(store)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": case.input},
    ]

    for step in range(MAX_STEPS):
        response = ctx.llm.chat(
            purpose="agent",
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            params=GENERATION_PARAMS,
            sample_slot=ctx.sample_slot,
        )
        assistant_message = copy.deepcopy(response.message)
        messages.append(assistant_message)
        raw_calls = assistant_message.get("tool_calls")
        if not raw_calls:
            content = assistant_message.get("content")
            if isinstance(content, str):
                final_response = content
            elif content is None:
                final_response = ""
            else:
                final_response = json.dumps(content, ensure_ascii=False)
            return AgentResult(
                final_response=final_response,
                final_state=store.snapshot(),
                tool_calls=list(ctx.tool_calls),
                messages=messages,
                stop_reason="completed",
            )

        if not isinstance(raw_calls, list):
            raw_calls = []
        for index, call in enumerate(raw_calls):
            if not isinstance(call, dict):
                call = {}
            function = call.get("function")
            if not isinstance(function, dict):
                function = {}
            call_id = call.get("id")
            if not isinstance(call_id, str) or not call_id:
                call_id = f"call_{step}_{index}"
            name = function.get("name")
            if not isinstance(name, str):
                name = ""
            raw_arguments = function.get("arguments")
            if isinstance(raw_arguments, str):
                arguments_text = raw_arguments
            elif raw_arguments is None:
                arguments_text = ""
            else:
                arguments_text = json.dumps(raw_arguments, ensure_ascii=False)
            tool_output = tools.execute(
                call_id=call_id,
                name=name,
                raw_arguments=arguments_text,
                step=step,
                ctx=ctx,
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": tool_output,
                }
            )

    return AgentResult(
        final_response="",
        final_state=store.snapshot(),
        tool_calls=list(ctx.tool_calls),
        messages=messages,
        stop_reason="max_steps",
        agent_error=f"Agent did not finish within {MAX_STEPS} model steps.",
    )
