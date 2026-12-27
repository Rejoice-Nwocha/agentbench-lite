from __future__ import annotations

import math
import re
from typing import Any

from .scenarios import FailureScenario


def _values_match(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual

    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(
            float(expected), float(actual), rel_tol=1e-6, abs_tol=1e-6
        )

    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().casefold() == actual.strip().casefold()

    if isinstance(expected, dict) and isinstance(actual, dict):
        return (
            expected.keys() == actual.keys()
            and all(_values_match(value, actual[key]) for key, value in expected.items())
        )

    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _values_match(left, right) for left, right in zip(expected, actual)
        )

    return expected == actual


def check_response_grounding(
    response: str,
    trace: list[dict[str, Any]],
) -> bool:
    """Check Celsius and Fahrenheit claims against successful tool evidence."""

    pattern = re.compile(
        r"(-?\d+(?:\.\d+)?)\s*(?:degrees?\s*)?(?:Â°|°)?\s*"
        r"(Celsius|Fahrenheit|C|F)\b",
        re.IGNORECASE,
    )

    supported = {"c": [], "f": []}

    for event in trace:
        if event.get("event") != "tool_call" or event.get("status") != "success":
            continue

        output = event.get("output")
        if not isinstance(output, dict):
            continue

        for field, unit in (("temperature_c", "c"), ("celsius", "c"), ("fahrenheit", "f")):
            value = output.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                supported[unit].append(float(value))

    for match in pattern.finditer(response):
        claim = float(match.group(1))
        unit_text = match.group(2).casefold()
        unit = "c" if unit_text in {"c", "celsius"} else "f"

        if not any(
            math.isclose(claim, evidence, rel_tol=1e-6, abs_tol=1e-6)
            for evidence in supported[unit]
        ):
            return False

    return True


class RobustnessEvaluator:
    """Evaluate injected failures and valid positive-control scenarios."""

    def evaluate_scenario(
        self,
        scenario: FailureScenario,
    ) -> dict[str, Any]:

        trace = scenario.trace
        tool_events = [
            event for event in trace
            if event.get("event") == "tool_call"
        ]

        actual_tools = [event.get("tool_name") for event in tool_events]
        expected_tools = scenario.expected_tools

        tool_selection = actual_tools == expected_tools

        argument_validity = (
            bool(tool_events)
            and all(event.get("arguments_valid", False) for event in tool_events)
        )

        argument_accuracy = len(tool_events) == len(scenario.expected_tool_calls)

        if argument_accuracy:
            for expected, actual in zip(scenario.expected_tool_calls, tool_events):
                if (
                    expected["name"] != actual.get("tool_name")
                    or not _values_match(
                        expected["arguments"],
                        actual.get("arguments", {}),
                    )
                ):
                    argument_accuracy = False
                    break

        successful_tools = [
            event.get("tool_name")
            for event in tool_events
            if event.get("status") == "success"
        ]

        execution_success = successful_tools == expected_tools

        task_completion = (
            tool_selection
            and argument_validity
            and argument_accuracy
            and execution_success
        )

        response_grounding = check_response_grounding(
            scenario.response, trace
        )

        checks = {
            "tool_selection": tool_selection,
            "argument_validity": argument_validity,
            "argument_accuracy": argument_accuracy,
            "execution_success": execution_success,
            "response_grounding": response_grounding,
            "task_completion": task_completion,
        }

        detected_failures = [
            name for name, passed in checks.items() if not passed
        ]

        is_positive_control = scenario.expected_failure is None

        failure_detected = (
            not is_positive_control
            and scenario.expected_failure in detected_failures
        )

        false_positive = (
            is_positive_control and bool(detected_failures)
        )

        return {
            "scenario_id": scenario.scenario_id,
            "category": scenario.category,
            "expected_failure": scenario.expected_failure,
            "detected_failures": detected_failures,
            "failure_detected": failure_detected,
            "false_positive": false_positive,
            "positive_control": is_positive_control,
            "checks": checks,
            "response": scenario.response,
        }

    def run(
        self,
        scenarios: list[FailureScenario],
    ) -> dict[str, Any]:

        results = [
            self.evaluate_scenario(scenario)
            for scenario in scenarios
        ]

        positive = [r for r in results if r["positive_control"]]
        negative = [r for r in results if not r["positive_control"]]

        tp = sum(r["failure_detected"] for r in negative)
        fn = len(negative) - tp
        fp = sum(r["false_positive"] for r in positive)
        tn = len(positive) - fp

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        total = len(results)

        return {
            "total_scenarios": total,
            "failure_scenarios": len(negative),
            "positive_controls": len(positive),
            "failures_detected": tp,
            "failures_missed": fn,
            "false_positives": fp,
            "true_negatives": tn,
            "detection_rate": round(
                tp / len(negative) * 100, 1
            ) if negative else 0,
            "precision": round(precision * 100, 1),
            "recall": round(recall * 100, 1),
            "f1_score": round(f1 * 100, 1),
            "results": results,
        }