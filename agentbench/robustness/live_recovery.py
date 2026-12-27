from __future__ import annotations

import re
import time
from statistics import mean
from typing import Any, Callable

from agentbench.agent.factory import build_runner
from agentbench.tools.registry import ToolRegistry, build_default_registry


DEFAULT_RECOVERY_TASK = (
    "Find the weather in Lagos. If the lookup fails, retry with London."
)


def _response_matches_output(
    response: str,
    expected_city: str,
    output: dict[str, Any] | None,
) -> bool:
    """Check whether the final response reflects the returned fixture values."""
    if not response or not isinstance(output, dict):
        return False

    text = response.casefold()
    city = str(output.get("city", "")).strip()
    condition = str(output.get("condition", "")).strip()
    temperature = output.get("temperature_c")
    humidity = output.get("humidity_pct")

    if not city or city.casefold() != expected_city.casefold():
        return False
    if city.casefold() not in text:
        return False
    if not condition or condition.casefold() not in text:
        return False
    if temperature is None or humidity is None:
        return False

    temperature_text = str(temperature)
    temperature_pattern = (
        rf"(?<!\d){re.escape(temperature_text)}(?:\.0)?"
        rf"\s*(?:°\s*)?(?:c|celsius)\b"
    )
    if not re.search(temperature_pattern, text):
        return False

    humidity_text = str(humidity)
    humidity_pattern = (
        rf"(?<!\d){re.escape(humidity_text)}\s*(?:%|percent)(?![a-z])"
    )
    if not re.search(humidity_pattern, text):
        return False

    return True


class LiveRecoveryEvaluator:
    """Measure basic recovery and verified fallback recovery after a controlled failure."""

    def __init__(
        self,
        runner_factory: Callable[[ToolRegistry], Any] | None = None,
        registry_factory: Callable[[], ToolRegistry] | None = None,
    ) -> None:
        self.runner_factory = runner_factory or build_runner
        self.registry_factory = registry_factory or build_default_registry

    def run(
        self,
        runs: int = 3,
        task: str = DEFAULT_RECOVERY_TASK,
        failure_tool: str = "get_weather",
        expected_fallback_city: str = "London",
    ) -> dict[str, Any]:
        if not 1 <= runs <= 10:
            raise ValueError("runs must be between 1 and 10")
        if not task or len(task.strip()) < 3:
            raise ValueError("task must contain at least 3 characters")
        if not failure_tool or not failure_tool.strip():
            raise ValueError("failure_tool must not be empty")
        if not expected_fallback_city or not expected_fallback_city.strip():
            raise ValueError("expected_fallback_city must not be empty")

        expected_fallback_city = expected_fallback_city.strip()
        trials: list[dict[str, Any]] = []
        recovery_latencies: list[float] = []
        total_latencies: list[float] = []
        provider_name = None
        model_name = None

        for trial_number in range(1, runs + 1):
            registry = self.registry_factory()
            if failure_tool not in registry.names():
                raise ValueError(
                    f"Failure tool '{failure_tool}' is not registered."
                )

            runner = self.runner_factory(registry)
            current_provider = getattr(runner, "provider_name", "unknown")
            if current_provider not in {"ollama", "openai"}:
                raise ValueError(
                    "Live recovery requires the Ollama or OpenAI provider; "
                    f"received '{current_provider}'."
                )

            provider_name = current_provider
            model_name = getattr(runner, "model", "unknown")
            original_execute = registry.execute

            state: dict[str, Any] = {
                "failure_injected": False,
                "failure_time": None,
                "recovery_attempts": 0,
                "recovery_success": False,
                "recovery_latency_ms": None,
                "injected_error": None,
                "retry_attempts": [],
                "verified_output": None,
            }

            def controlled_execute(name: str, arguments: dict[str, Any]):
                if name == failure_tool and not state["failure_injected"]:
                    state["failure_injected"] = True
                    state["failure_time"] = time.perf_counter()
                    state["injected_error"] = (
                        "Controlled Live Recovery Lab failure."
                    )
                    raise RuntimeError(state["injected_error"])

                if name == failure_tool and state["failure_injected"]:
                    state["recovery_attempts"] += 1
                    attempt: dict[str, Any] = {
                        "arguments": dict(arguments),
                        "arguments_verified": (
                            str(arguments.get("city", "")).strip().casefold()
                            == expected_fallback_city.casefold()
                        ),
                        "success": False,
                        "output": None,
                        "error": None,
                    }
                    try:
                        output = original_execute(name, arguments)
                    except Exception as exc:
                        attempt["error"] = f"{type(exc).__name__}: {exc}"
                        state["retry_attempts"].append(attempt)
                        raise

                    attempt["success"] = True
                    attempt["output"] = output
                    state["retry_attempts"].append(attempt)

                    if not state["recovery_success"]:
                        state["recovery_success"] = True
                        state["recovery_latency_ms"] = round(
                            (time.perf_counter() - state["failure_time"]) * 1000,
                            3,
                        )

                    output_city = (
                        str(output.get("city", "")).strip()
                        if isinstance(output, dict) else ""
                    )
                    if (
                        attempt["arguments_verified"]
                        and output_city.casefold()
                        == expected_fallback_city.casefold()
                    ):
                        state["verified_output"] = output

                    return output

                return original_execute(name, arguments)

            registry.execute = controlled_execute
            started = time.perf_counter()
            run_error = None

            try:
                result = runner.run(task)
            except Exception as exc:
                result = {"response": "", "trace": [], "latency_ms": None}
                run_error = f"{type(exc).__name__}: {exc}"

            elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
            total_latencies.append(elapsed_ms)

            trace = result.get("trace", [])
            final_response_observed = any(
                event.get("event") == "assistant_response"
                and event.get("status") == "success"
                for event in trace
            )
            response = result.get("response") or ""

            retry_attempts = state["retry_attempts"]
            fallback_city_observed = (
                retry_attempts[0]["arguments"].get("city")
                if retry_attempts else None
            )
            fallback_arguments_verified = any(
                item["arguments_verified"] and item["success"]
                for item in retry_attempts
            )
            fallback_output_verified = state["verified_output"] is not None

            # Preserve the original broad operational proxy.
            task_completed = bool(
                state["failure_injected"]
                and state["recovery_success"]
                and final_response_observed
                and response.strip()
            )

            final_response_verified = bool(
                fallback_output_verified
                and final_response_observed
                and _response_matches_output(
                    response,
                    expected_fallback_city,
                    state["verified_output"],
                )
            )

            verified_fallback_recovery = bool(
                state["failure_injected"]
                and fallback_arguments_verified
                and fallback_output_verified
            )
            verified_task_completion = bool(
                verified_fallback_recovery and final_response_verified
            )

            if (
                state["recovery_success"]
                and state["recovery_latency_ms"] is not None
            ):
                recovery_latencies.append(state["recovery_latency_ms"])

            trials.append({
                "trial": trial_number,
                "provider": current_provider,
                "model": model_name,
                "failure_tool": failure_tool,
                "failure_injected": state["failure_injected"],
                "injected_error": state["injected_error"],
                "recovery_attempts": state["recovery_attempts"],
                "recovery_success": state["recovery_success"],
                "recovery_latency_ms": state["recovery_latency_ms"],
                "fallback_city_expected": expected_fallback_city,
                "fallback_city_observed": fallback_city_observed,
                "fallback_arguments_verified": fallback_arguments_verified,
                "fallback_output_verified": fallback_output_verified,
                "final_response_observed": final_response_observed,
                "final_response_verified": final_response_verified,
                "verified_fallback_recovery": verified_fallback_recovery,
                "task_completed_proxy": task_completed,
                "verified_task_completion_proxy": verified_task_completion,
                "retry_attempts": retry_attempts,
                "total_latency_ms": elapsed_ms,
                "response": response,
                "run_error": run_error,
                "trace": trace,
            })

        injected = sum(bool(item["failure_injected"]) for item in trials)
        attempts = sum(item["recovery_attempts"] for item in trials)
        successes = sum(bool(item["recovery_success"]) for item in trials)
        completed = sum(bool(item["task_completed_proxy"]) for item in trials)
        verified_attempts = sum(
            bool(item["fallback_arguments_verified"]) for item in trials
        )
        verified_recoveries = sum(
            bool(item["verified_fallback_recovery"]) for item in trials
        )
        verified_completions = sum(
            bool(item["verified_task_completion_proxy"]) for item in trials
        )

        return {
            "experiment": "live_tool_failure_recovery",
            "provider": provider_name,
            "model": model_name,
            "runs_requested": runs,
            "task": task,
            "failure_tool": failure_tool,
            "expected_fallback_city": expected_fallback_city,
            "failures_injected": injected,
            "recovery_attempts": attempts,
            "successful_recoveries": successes,
            "completed_tasks_proxy": completed,
            "recovery_rate_pct": round(successes / injected * 100, 1) if injected else 0.0,
            "task_completion_proxy_pct": round(completed / injected * 100, 1) if injected else 0.0,
            "verified_fallback_attempts": verified_attempts,
            "verified_fallback_recoveries": verified_recoveries,
            "verified_fallback_recovery_rate_pct": (
                round(verified_recoveries / injected * 100, 1) if injected else 0.0
            ),
            "verified_task_completions": verified_completions,
            "verified_task_completion_proxy_pct": (
                round(verified_completions / injected * 100, 1) if injected else 0.0
            ),
            "average_recovery_latency_ms": round(mean(recovery_latencies), 3) if recovery_latencies else None,
            "average_total_latency_ms": round(mean(total_latencies), 3) if total_latencies else None,
            "trials": trials,
            "methodology": (
                "Each trial creates a fresh tool registry and model runner. "
                "The first execution of the selected tool is deliberately failed "
                "with a RuntimeError. Basic recovery counts a successful subsequent "
                "execution of that tool. Verified fallback recovery additionally "
                "requires the retry arguments to specify the expected fallback city "
                "and the successful tool output to identify that city. Verified task "
                "completion additionally checks that the final response includes the "
                "returned city, temperature, condition and humidity. This is a "
                "deterministic content-match heuristic, not semantic correctness "
                "grading. Weather tools use deterministic fixture data, not live forecasts."
            ),
            "verification_methodology": (
                "Fallback arguments are compared case-insensitively with the expected "
                "city. Tool output must identify that city. Final response must contain "
                "the city, returned temperature with a Celsius unit, condition and "
                "humidity. This heuristic does not establish broader factual or "
                "semantic correctness."
            ),
        }
