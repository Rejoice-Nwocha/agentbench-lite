from types import SimpleNamespace

from agentbench.agent.ollama_runner import OllamaToolCallingRunner
from agentbench.tools.registry import build_default_registry


class FakeCompletions:
    def __init__(self):
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            tool_call = SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(
                    name="convert_celsius_to_fahrenheit",
                    arguments='{"celsius": 25}'
                )
            )
            message = SimpleNamespace(
                tool_calls=[tool_call],
                model_dump=lambda **kwargs: {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "convert_celsius_to_fahrenheit",
                            "arguments": '{"celsius": 25}'
                        }
                    }]
                },
                content=None,
            )
        else:
            message = SimpleNamespace(tool_calls=[], content="25°C is 77°F.")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=FakeCompletions())


def test_ollama_runner_executes_tool_and_returns_provider():
    runner = OllamaToolCallingRunner(
        build_default_registry(),
        model="qwen2.5:3b",
        client=FakeClient(),
    )
    result = runner.run("Convert 25 Celsius to Fahrenheit.")
    assert result["provider"] == "ollama"
    assert result["model"] == "qwen2.5:3b"
    assert any(event.get("tool_name") == "convert_celsius_to_fahrenheit"
               for event in result["trace"])
    assert result["response"] == "25°C is 77°F."
