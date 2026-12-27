from __future__ import annotations

import re
import time
import uuid
from typing import Any

from agentbench.tools.registry import ToolRegistry


class AgentRunner:
    """A predictable mock agent that plans simple tool calls from user text."""

    def __init__(self, registry: ToolRegistry, max_steps: int = 5) -> None:
        self.registry = registry
        self.max_steps = max_steps

    def run(self, task: str) -> dict[str, Any]:
        run_id = str(uuid.uuid4())
        started = time.perf_counter()
        trace: list[dict[str, Any]] = []
        normalized = task.lower()
        calls: list[tuple[str, dict[str, Any]]] = []

        # Deliberately small planner: explicit patterns make this mock auditable.
        city_match = re.search(r"\b(?:in|for|at)\s+([a-z][a-z -]{1,30}?)(?=\s*(?:,|\band\b|\.|$))", normalized)
        if "weather" in normalized and city_match:
            city = city_match.group(1).strip().title()
            calls.append(("get_weather", {"city": city}))

        temp_match = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:°\s*)?(?:c|celsius)\b", normalized)
        if ("convert" in normalized or "fahrenheit" in normalized) and temp_match:
            calls.append(("convert_celsius_to_fahrenheit", {"celsius": float(temp_match.group(1))}))

        if not calls:
            trace.append({
                "step": 1, "event": "planner_no_match", "status": "not_planned",
                "detail": "The mock planner could not map this task to a supported tool pattern.",
            })
            return self._result(run_id, task, trace, "I could not identify a supported tool action.", started)

        results: list[dict[str, Any]] = []
        for index, (tool_name, arguments) in enumerate(calls[: self.max_steps], start=1):
            event: dict[str, Any] = {
                "step": index,
                "event": "tool_call",
                "tool_name": tool_name,
                "arguments": arguments,
                "arguments_valid": True,
            }
            try:
                output = self.registry.execute(tool_name, arguments)
                event.update({"status": "success", "output": output})
                results.append({"tool_name": tool_name, "output": output})
            except (KeyError, ValueError) as exc:
                event.update({"status": "error", "error": str(exc), "arguments_valid": False})
            trace.append(event)

        response = self._compose_response(results)
        return self._result(run_id, task, trace, response, started)

    @staticmethod
    def _compose_response(results: list[dict[str, Any]]) -> str:
        if not results:
            return "I attempted the requested action but no tool completed successfully."
        parts: list[str] = []
        for item in results:
            name, output = item["tool_name"], item["output"]
            if name == "get_weather":
                parts.append(
                    f"Mock weather for {output['city']}: {output['temperature_c']}°C, "
                    f"{output['condition']}. This is sample data, not a live forecast."
                )
            elif name == "convert_celsius_to_fahrenheit":
                parts.append(f"{output['celsius']}°C is {output['fahrenheit']}°F.")
        return " ".join(parts)

    @staticmethod
    def _result(run_id: str, task: str, trace: list[dict[str, Any]], response: str, started: float) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "task": task,
            "response": response,
            "trace": trace,
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        }
