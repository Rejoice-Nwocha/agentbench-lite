from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any

from agentbench.tools.registry import ToolRegistry


class OpenAIToolCallingRunner:
    provider_name = "openai"
    """Real model-driven tool calling via the OpenAI Chat Completions API.

    The API key is read only from the server environment. It is never accepted
    from a browser request or written to traces.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        model: str | None = None,
        max_steps: int = 6,
        client: Any | None = None,
    ) -> None:
        self.registry = registry
        self.model = model or os.getenv("AGENTBENCH_MODEL", "gpt-4o-mini")
        self.max_steps = max_steps
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "OpenAI provider selected but SDK is missing. Install with: pip install -e '.[openai]'"
                ) from exc
            if not os.getenv("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY is not set in the API server environment.")
            client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.client = client

    def run(self, task: str) -> dict[str, Any]:
        run_id = str(uuid.uuid4())
        started = time.perf_counter()
        trace: list[dict[str, Any]] = []
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an assistant that solves tasks using the available tools when useful. "
                    "Do not invent tool results. If a tool fails, explain the failure. "
                    "Weather tools return deterministic sample data, not live forecasts."
                ),
            },
            {"role": "user", "content": task},
        ]
        tool_schemas = self._tool_schemas()
        response_text = ""

        for step in range(1, self.max_steps + 1):
            try:
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=tool_schemas,
                    tool_choice="auto",
                    temperature=0,
                )
            except Exception as exc:  # provider/network errors are visible in the trace
                trace.append({"step": step, "event": "provider_error", "status": "error", "error": str(exc)})
                response_text = "The model provider request failed. See the execution trace for details."
                break

            message = completion.choices[0].message
            tool_calls = getattr(message, "tool_calls", None) or []
            if not tool_calls:
                response_text = message.content or "The model returned no text response."
                trace.append({"step": step, "event": "assistant_response", "status": "success"})
                break

            messages.append(message.model_dump(exclude_none=True))
            for call in tool_calls:
                tool_name = call.function.name
                raw_arguments = call.function.arguments or "{}"
                event: dict[str, Any] = {
                    "step": step,
                    "event": "tool_call",
                    "tool_name": tool_name,
                    "raw_arguments": raw_arguments,
                    "arguments_valid": False,
                }
                try:
                    arguments = json.loads(raw_arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must be a JSON object.")
                    event["arguments"] = arguments
                    output = self.registry.execute(tool_name, arguments)
                    event.update({"status": "success", "arguments_valid": True, "output": output})
                    tool_content = json.dumps({"ok": True, "result": output}, ensure_ascii=False)
                except Exception as exc:
                    event.update({
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    })
                    tool_content = json.dumps({
                        "ok": False,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    })

                trace.append(event)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": tool_content,
                })
        else:
            response_text = f"Stopped after reaching the maximum of {self.max_steps} model steps."
            trace.append({"step": self.max_steps, "event": "step_limit", "status": "limit_reached"})

        return {
            "run_id": run_id,
            "task": task,
            "provider": self.provider_name,
            "model": self.model,
            "response": response_text,
            "trace": trace,
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        }

    def _tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["parameters"],
                },
            }
            for tool in self.registry.describe()
        ]
