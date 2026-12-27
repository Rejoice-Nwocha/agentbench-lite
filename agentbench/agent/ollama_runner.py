from __future__ import annotations

import os
from typing import Any

from agentbench.agent.openai_runner import OpenAIToolCallingRunner
from agentbench.tools.registry import ToolRegistry


class OllamaToolCallingRunner(OpenAIToolCallingRunner):
    """Local tool-calling runner through Ollama's OpenAI-compatible API.

    No API key or hosted inference service is required. The Ollama daemon and
    requested model must already be installed and running locally.
    """

    provider_name = "ollama"

    def __init__(
        self,
        registry: ToolRegistry,
        model: str | None = None,
        max_steps: int = 6,
        client: Any | None = None,
    ) -> None:
        selected_model = model or os.getenv("AGENTBENCH_MODEL", "qwen2.5:3b")
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "Ollama provider uses the OpenAI-compatible SDK. "
                    "Install it with: pip install -e '.[openai,dev]'"
                ) from exc
            base_url = os.getenv("AGENTBENCH_BASE_URL", "http://127.0.0.1:11434/v1")
            client = OpenAI(base_url=base_url, api_key="ollama")
        super().__init__(
            registry=registry,
            model=selected_model,
            max_steps=max_steps,
            client=client,
        )
