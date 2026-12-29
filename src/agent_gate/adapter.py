"""Agent adapter protocol and dynamic loading."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from agent_gate.models import AgentResult, EvalCase, TrialContext


class AdapterLoadError(RuntimeError):
    """The configured adapter import string could not be loaded."""


@runtime_checkable
class AgentAdapter(Protocol):
    name: str

    def run(self, case: EvalCase, ctx: TrialContext) -> AgentResult:
        """Run one fresh trial and return the outcome."""


def load_adapter_factory(adapter_ref: str) -> Callable[[], AgentAdapter]:
    module_name, separator, attribute = adapter_ref.partition(":")
    if not separator:
        raise AdapterLoadError(f"adapter reference must be 'module:name', got {adapter_ref!r}")
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise AdapterLoadError(f"could not import adapter module {module_name!r}: {exc}") from exc
    try:
        factory = getattr(module, attribute)
    except AttributeError as exc:
        raise AdapterLoadError(f"adapter {attribute!r} not found in module {module_name!r}") from exc
    if not callable(factory):
        raise AdapterLoadError(f"adapter {adapter_ref!r} is not callable")
    if isinstance(factory, type) and not callable(getattr(factory, "run", None)):
        raise AdapterLoadError(f"adapter class {adapter_ref!r} has no run(case, ctx) method")
    return factory
