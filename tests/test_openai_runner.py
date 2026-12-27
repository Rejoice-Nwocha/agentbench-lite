from types import SimpleNamespace

from agentbench.agent.openai_runner import OpenAIToolCallingRunner
from agentbench.tools.registry import build_default_registry


class FakeCompletions:
    def __init__(self):
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            function = SimpleNamespace(name="convert_celsius_to_fahrenheit", arguments='{"celsius": 25}')
            tool_call = SimpleNamespace(id="call_1", function=function)
            message = SimpleNamespace(tool_calls=[tool_call], content=None, model_dump=lambda **_: {
                "role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "convert_celsius_to_fahrenheit", "arguments": '{"celsius": 25}'}}]
            })
        else:
            message = SimpleNamespace(tool_calls=[], content="25°C is 77°F.")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=FakeCompletions())


def test_openai_runner_executes_model_tool_call():
    runner = OpenAIToolCallingRunner(build_default_registry(), client=FakeClient())
    result = runner.run("Convert 25 Celsius to Fahrenheit.")
    assert result["provider"] == "openai"
    assert result["trace"][0]["tool_name"] == "convert_celsius_to_fahrenheit"
    assert result["trace"][0]["status"] == "success"
    assert "77°F" in result["response"]


def test_openai_runner_passes_tool_schema_to_model():
    client = FakeClient()
    runner = OpenAIToolCallingRunner(build_default_registry(), client=client)
    runner.run("Convert 25 Celsius to Fahrenheit.")
    assert client.chat.completions.calls == 2
