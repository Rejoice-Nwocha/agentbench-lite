from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ValidationError


class WeatherInput(BaseModel):
    city: str


class TemperatureInput(BaseModel):
    celsius: float


@dataclass
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[..., dict[str, Any]]

    def schema(self) -> dict[str, Any]:
        return self.input_model.model_json_schema()


class ToolRegistry:
    """Registers tools, validates arguments and executes handlers."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def describe(self) -> list[dict[str, Any]]:
        return [
            {"name": t.name, "description": t.description, "parameters": t.schema()}
            for t in self._tools.values()
        ]

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"Unknown tool: {name}")
        try:
            validated = tool.input_model.model_validate(arguments)
        except ValidationError as exc:
            raise ValueError(f"Invalid arguments for {name}: {exc}") from exc
        return tool.handler(**validated.model_dump())

    def names(self) -> list[str]:
        return list(self._tools)


def _mock_weather(city: str) -> dict[str, Any]:
    # Deterministic fixture: no network calls and no claim of live weather.
    conditions = {
        "lagos": {"temperature_c": 30, "condition": "Partly cloudy", "humidity_pct": 78},
        "london": {"temperature_c": 12, "condition": "Cloudy", "humidity_pct": 68},
        "nairobi": {"temperature_c": 24, "condition": "Sunny", "humidity_pct": 45},
    }
    result = conditions.get(city.strip().lower())
    if result is None:
        result = {"temperature_c": 22, "condition": "Mock conditions unavailable", "humidity_pct": None}
    return {"city": city.strip().title(), **result, "source": "deterministic_mock"}


def _celsius_to_fahrenheit(celsius: float) -> dict[str, Any]:
    return {"celsius": celsius, "fahrenheit": round((celsius * 9 / 5) + 32, 1)}


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Tool(
        name="get_weather",
        description="Return deterministic mock weather for a city. This is fixture data, not live weather.",
        input_model=WeatherInput,
        handler=_mock_weather,
    ))
    registry.register(Tool(
        name="convert_celsius_to_fahrenheit",
        description="Convert a temperature from degrees Celsius to degrees Fahrenheit.",
        input_model=TemperatureInput,
        handler=_celsius_to_fahrenheit,
    ))
    return registry
