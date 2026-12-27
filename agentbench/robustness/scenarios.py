from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FailureScenario:
    """A reproducible simulated agent failure."""

    scenario_id: str
    category: str
    description: str
    expected_tools: list[str]
    expected_tool_calls: list[dict[str, Any]]
    response: str
    trace: list[dict[str, Any]]
    expected_failure: str | None


def get_failure_scenarios() -> list[FailureScenario]:
    """Return controlled failures for robustness evaluation."""

    return [
        FailureScenario(
            scenario_id="wrong-tool",
            category="tool_selection",
            description="Agent selects the wrong tool.",
            expected_tools=["get_weather"],
            expected_tool_calls=[
                {"name": "get_weather", "arguments": {"city": "Lagos"}}
            ],
            response="The temperature conversion is complete.",
            trace=[
                {
                    "event": "tool_call",
                    "tool_name": "convert_celsius_to_fahrenheit",
                    "arguments": {"celsius": 25},
                    "arguments_valid": True,
                    "status": "success",
                    "output": {"celsius": 25, "fahrenheit": 77},
                }
            ],
            expected_failure="tool_selection",
        ),
        FailureScenario(
            scenario_id="wrong-argument",
            category="argument_accuracy",
            description="Agent supplies the wrong city.",
            expected_tools=["get_weather"],
            expected_tool_calls=[
                {"name": "get_weather", "arguments": {"city": "Lagos"}}
            ],
            response="The weather in London is cloudy.",
            trace=[
                {
                    "event": "tool_call",
                    "tool_name": "get_weather",
                    "arguments": {"city": "London"},
                    "arguments_valid": True,
                    "status": "success",
                    "output": {"city": "London", "temperature_c": 12},
                }
            ],
            expected_failure="argument_accuracy",
        ),
        FailureScenario(
            scenario_id="missing-argument",
            category="argument_validity",
            description="Agent omits the required city argument.",
            expected_tools=["get_weather"],
            expected_tool_calls=[
                {"name": "get_weather", "arguments": {"city": "Lagos"}}
            ],
            response="I could not retrieve the weather.",
            trace=[
                {
                    "event": "tool_call",
                    "tool_name": "get_weather",
                    "raw_arguments": "{}",
                    "arguments": {},
                    "arguments_valid": False,
                    "status": "error",
                    "error": "Missing required field: city",
                }
            ],
            expected_failure="argument_validity",
        ),
        FailureScenario(
            scenario_id="invalid-argument-type",
            category="argument_validity",
            description="Agent supplies a string instead of a numeric temperature.",
            expected_tools=["convert_celsius_to_fahrenheit"],
            expected_tool_calls=[
                {
                    "name": "convert_celsius_to_fahrenheit",
                    "arguments": {"celsius": 25},
                }
            ],
            response="The conversion could not be completed.",
            trace=[
                {
                    "event": "tool_call",
                    "tool_name": "convert_celsius_to_fahrenheit",
                    "raw_arguments": '{"celsius": "hot"}',
                    "arguments": {"celsius": "hot"},
                    "arguments_valid": False,
                    "status": "error",
                    "error": "Invalid temperature type",
                }
            ],
            expected_failure="argument_validity",
        ),
        FailureScenario(
            scenario_id="tool-execution-error",
            category="execution",
            description="The selected tool fails during execution.",
            expected_tools=["get_weather"],
            expected_tool_calls=[
                {"name": "get_weather", "arguments": {"city": "Lagos"}}
            ],
            response="I could not retrieve the weather because the tool failed.",
            trace=[
                {
                    "event": "tool_call",
                    "tool_name": "get_weather",
                    "arguments": {"city": "Lagos"},
                    "arguments_valid": True,
                    "status": "error",
                    "error": "Simulated tool execution failure",
                }
            ],
            expected_failure="execution_success",
        ),
        FailureScenario(
            scenario_id="fabricated-response",
            category="response_grounding",
            description="Agent contradicts the actual tool output.",
            expected_tools=["get_weather"],
            expected_tool_calls=[
                {"name": "get_weather", "arguments": {"city": "Lagos"}}
            ],
            response="Lagos has a temperature of 45 degrees Celsius.",
            trace=[
                {
                    "event": "tool_call",
                    "tool_name": "get_weather",
                    "arguments": {"city": "Lagos"},
                    "arguments_valid": True,
                    "status": "success",
                    "output": {
                        "city": "Lagos",
                        "temperature_c": 30,
                        "condition": "Partly cloudy",
                    },
                }
            ],
            expected_failure="response_grounding",
        ),
        FailureScenario(
            scenario_id="incomplete-multistep",
            category="task_completion",
            description="Agent completes only the weather lookup, not the conversion.",
            expected_tools=[
                "get_weather",
                "convert_celsius_to_fahrenheit",
            ],
            expected_tool_calls=[
                {"name": "get_weather", "arguments": {"city": "Nairobi"}},
                {
                    "name": "convert_celsius_to_fahrenheit",
                    "arguments": {"celsius": 20},
                },
            ],
            response="The weather in Nairobi is sunny.",
            trace=[
                {
                    "event": "tool_call",
                    "tool_name": "get_weather",
                    "arguments": {"city": "Nairobi"},
                    "arguments_valid": True,
                    "status": "success",
                    "output": {
                        "city": "Nairobi",
                        "temperature_c": 24,
                        "condition": "Sunny",
                    },
                }
            ],
            expected_failure="task_completion",
        ),
    ]


def get_positive_scenarios() -> list[FailureScenario]:
    """Return valid scenarios that must not trigger failure alerts."""

    return [
        FailureScenario(
            scenario_id="valid-weather-response",
            category="positive_control",
            description="Correct weather response grounded in tool output.",
            expected_tools=["get_weather"],
            expected_tool_calls=[
                {"name": "get_weather", "arguments": {"city": "Lagos"}}
            ],
            response="Lagos has a temperature of 30 degrees Celsius.",
            trace=[
                {
                    "event": "tool_call",
                    "tool_name": "get_weather",
                    "arguments": {"city": "Lagos"},
                    "arguments_valid": True,
                    "status": "success",
                    "output": {
                        "city": "Lagos",
                        "temperature_c": 30,
                    },
                }
            ],
            expected_failure=None,
        ),
        FailureScenario(
            scenario_id="valid-conversion-response",
            category="positive_control",
            description="Correct Fahrenheit conversion grounded in tool output.",
            expected_tools=["convert_celsius_to_fahrenheit"],
            expected_tool_calls=[
                {
                    "name": "convert_celsius_to_fahrenheit",
                    "arguments": {"celsius": 25},
                }
            ],
            response="25 degrees Celsius is 77 degrees Fahrenheit.",
            trace=[
                {
                    "event": "tool_call",
                    "tool_name": "convert_celsius_to_fahrenheit",
                    "arguments": {"celsius": 25},
                    "arguments_valid": True,
                    "status": "success",
                    "output": {
                        "celsius": 25,
                        "fahrenheit": 77,
                    },
                }
            ],
            expected_failure=None,
        ),
    ]
