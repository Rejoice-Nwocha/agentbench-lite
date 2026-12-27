
from types import SimpleNamespace

from agentbench.agent.ollama_runner import OllamaToolCallingRunner
from agentbench.tools.registry import build_default_registry


class RecoveryCompletions:
    def __init__(self):
        self.calls = 0
        self.received_tool_errors = []

    def create(self, **kwargs):
        self.calls += 1

        if self.calls == 1:
            tool_call = SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(
                    name="get_weather",
                    arguments='{"city": "Lagos"}',
                ),
            )

            message = SimpleNamespace(
                tool_calls=[tool_call],
                content=None,
                model_dump=lambda **kwargs: {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Lagos"}',
                        },
                    }],
                },
            )

        elif self.calls == 2:
            tool_messages = [
                message for message in kwargs["messages"]
                if message.get("role") == "tool"
            ]

            self.received_tool_errors = [
                message["content"] for message in tool_messages
            ]

            tool_call = SimpleNamespace(
                id="call_2",
                function=SimpleNamespace(
                    name="get_weather",
                    arguments='{"city": "London"}',
                ),
            )

            message = SimpleNamespace(
                tool_calls=[tool_call],
                content=None,
                model_dump=lambda **kwargs: {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "London"}',
                        },
                    }],
                },
            )

        else:
            tool_messages = [
                message for message in kwargs["messages"]
                if message.get("role") == "tool"
            ]

            self.received_tool_errors.extend(
                message["content"] for message in tool_messages
            )

            message = SimpleNamespace(
                tool_calls=[],
                content="The Lagos lookup failed. I retried with London and retrieved cloudy conditions.",
            )

        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)]
        )


class RecoveryClient:
    def __init__(self):
        self.completions = RecoveryCompletions()
        self.chat = SimpleNamespace(
            completions=self.completions
        )


def test_agent_recovers_after_tool_execution_failure():
    registry = build_default_registry()

    original_execute = registry.execute

    def failing_execute(name, arguments):
        if arguments.get("city") == "Lagos":
            raise RuntimeError("Simulated weather service failure.")

        return original_execute(name, arguments)

    registry.execute = failing_execute

    client = RecoveryClient()

    runner = OllamaToolCallingRunner(
        registry,
        model="qwen2.5:3b",
        client=client,
    )

    result = runner.run(
        "Find the weather in Lagos. If the lookup fails, retry with London."
    )

    failed_calls = [
        event for event in result["trace"]
        if event.get("status") == "error"
    ]

    successful_calls = [
        event for event in result["trace"]
        if event.get("status") == "success"
        and event.get("event") == "tool_call"
    ]

    assert len(failed_calls) == 1
    assert failed_calls[0]["error_type"] == "RuntimeError"

    assert len(successful_calls) == 1
    assert successful_calls[0]["arguments"]["city"] == "London"

    assert client.completions.calls == 3
    assert result["provider"] == "ollama"
    assert "retrieved cloudy conditions" in result["response"]
