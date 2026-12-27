from __future__ import annotations

import os
from typing import Any

from agentbench.agent.runner import AgentRunner
from agentbench.tools.registry import ToolRegistry


def build_runner(registry: ToolRegistry) -> Any:
    provider = os.getenv("AGENTBENCH_PROVIDER", "mock").strip().lower()
    if provider == "mock":
        return AgentRunner(registry)
    if provider == "openai":
        from agentbench.agent.openai_runner import OpenAIToolCallingRunner
        return OpenAIToolCallingRunner(registry)
    if provider == "ollama":
        from agentbench.agent.ollama_runner import OllamaToolCallingRunner
        return OllamaToolCallingRunner(registry)
    raise RuntimeError(f"Unsupported AGENTBENCH_PROVIDER: {provider}")
