from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

DEFAULT_BENCHMARK = Path(__file__).resolve().parents[2] / "data" / "benchmark.json"


def load_benchmark(path: str | Path | None = None) -> list[dict[str, Any]]:
    benchmark_path = Path(path) if path else DEFAULT_BENCHMARK
    with benchmark_path.open(encoding="utf-8") as file:
        return json.load(file)


def values_match(expected: Any, actual: Any) -> bool:
    """Compare expected and actual arguments, allowing small numeric differences."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual

    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(expected), float(actual), rel_tol=1e-6, abs_tol=1e-6)

    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().casefold() == actual.strip().casefold()

    if isinstance(expected, dict) and isinstance(actual, dict):
        return (
            expected.keys() == actual.keys()
            and all(values_match(value, actual[key]) for key, value in expected.items())
        )

    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            values_match(left, right) for left, right in zip(expected, actual)
        )

    return expected == actual


class Evaluator:
    def __init__(self, runner: Any) -> None:
        self.runner = runner

    def evaluate_case(self, case: dict[str, Any]) -> dict[str, Any]:
        result = self.runner.run(case["task"])
        trace = result.get("trace", [])

        tool_events = [
            event for event in trace
            if event.get("event") == "tool_call"
        ]

        expected_tools = case.get("expected_tools", [])
        actual_tools = [
            event.get("tool_name") for event in tool_events
        ]
        successful_tools = [
            event.get("tool_name") for event in tool_events
            if event.get("status") == "success"
        ]

        tool_selection = actual_tools == expected_tools
        execution_success = successful_tools == expected_tools

        argument_validity = (
            bool(tool_events)
            and all(event.get("arguments_valid", False) for event in tool_events)
        )

        expected_calls = case.get("expected_tool_calls")

        if expected_calls is not None:
            argument_accuracy = len(tool_events) == len(expected_calls)

            if argument_accuracy:
                for expected, actual in zip(expected_calls, tool_events):
                    actual_arguments = actual.get("arguments", {})
                    if (
                        expected.get("name") != actual.get("tool_name")
                        or not values_match(
                            expected.get("arguments", {}),
                            actual_arguments,
                        )
                    ):
                        argument_accuracy = False
                        break
        else:
            argument_accuracy = argument_validity

        response = result.get("response", "")
        response_lower = response.casefold()
        expected_terms = case.get("expected_response_terms", [])
        response_match = all(
            term.casefold() in response_lower
            for term in expected_terms
        )

        task_success = (
            tool_selection
            and argument_validity
            and argument_accuracy
            and execution_success
            and response_match
        )

        scores = {
            "tool_selection_accuracy": int(tool_selection),
            "argument_validity": int(argument_validity),
            "argument_accuracy": int(argument_accuracy),
            "execution_success": int(execution_success),
            "response_match": int(response_match),
            "task_success": int(task_success),
        }

        return {
            "case_id": case["id"],
            "category": case["category"],
            "task": case["task"],
            "scores": scores,
            "score_pct": round(
                sum(scores.values()) / len(scores) * 100, 1
            ),
            "passed": task_success,
            "response": response,
            "trace": trace,
            "latency_ms": result.get("latency_ms", 0),
        }

    def run(self, cases: list[dict[str, Any]]) -> dict[str, Any]:
        results = [
            self.evaluate_case(case)
            for case in cases
        ]

        count = len(results)

        if not count:
            return {
                "total_cases": 0,
                "passed": 0,
                "pass_rate": 0,
                "average_latency_ms": 0,
                "metrics": {},
                "results": [],
            }

        metric_names = list(results[0]["scores"])

        metrics = {
            name: round(
                sum(result["scores"][name] for result in results)
                / count * 100,
                1,
            )
            for name in metric_names
        }

        return {
            "total_cases": count,
            "passed": sum(result["passed"] for result in results),
            "pass_rate": round(
                sum(result["passed"] for result in results)
                / count * 100,
                1,
            ),
            "average_latency_ms": round(
                sum(result["latency_ms"] for result in results) / count,
                3,
            ),
            "metrics": metrics,
            "results": results,
        }
