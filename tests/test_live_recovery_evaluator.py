from agentbench.robustness.live_recovery import LiveRecoveryEvaluator
from agentbench.tools.registry import build_default_registry


class FakeLiveRunner:
    provider_name = "ollama"
    model = "fake-test-model"
    fallback_city = "London"
    response_override = None

    def __init__(self, registry):
        self.registry = registry

    def run(self, task):
        trace = []
        try:
            self.registry.execute("get_weather", {"city": "Lagos"})
        except RuntimeError as exc:
            trace.append({
                "event": "tool_call",
                "tool_name": "get_weather",
                "status": "error",
                "error_type": type(exc).__name__,
            })

        arguments = {"city": self.fallback_city}
        output = self.registry.execute("get_weather", arguments)
        trace.append({
            "event": "tool_call",
            "tool_name": "get_weather",
            "status": "success",
            "arguments": arguments,
            "output": output,
        })
        trace.append({
            "event": "assistant_response",
            "status": "success",
        })

        response = self.response_override or (
            f"The weather in {output['city']} is {output['temperature_c']}°C, "
            f"{output['condition']}, with humidity at {output['humidity_pct']}%."
        )
        return {"response": response, "trace": trace}


def test_live_recovery_evaluator_measures_verified_fallback_success():
    evaluator = LiveRecoveryEvaluator(
        runner_factory=FakeLiveRunner,
        registry_factory=build_default_registry,
    )
    result = evaluator.run(runs=2)

    assert result["failures_injected"] == 2
    assert result["recovery_attempts"] == 2
    assert result["successful_recoveries"] == 2
    assert result["completed_tasks_proxy"] == 2
    assert result["recovery_rate_pct"] == 100.0
    assert result["verified_fallback_recoveries"] == 2
    assert result["verified_fallback_recovery_rate_pct"] == 100.0
    assert result["verified_task_completions"] == 2
    assert result["verified_task_completion_proxy_pct"] == 100.0
    assert all(item["final_response_verified"] for item in result["trials"])


def test_basic_recovery_does_not_count_wrong_fallback_city_as_verified():
    class WrongFallbackRunner(FakeLiveRunner):
        fallback_city = "Paris"

    evaluator = LiveRecoveryEvaluator(
        runner_factory=WrongFallbackRunner,
        registry_factory=build_default_registry,
    )
    result = evaluator.run(runs=1)

    trial = result["trials"][0]
    assert trial["recovery_success"] is True
    assert trial["task_completed_proxy"] is True
    assert trial["fallback_city_observed"] == "Paris"
    assert trial["fallback_arguments_verified"] is False
    assert trial["verified_fallback_recovery"] is False
    assert result["recovery_rate_pct"] == 100.0
    assert result["verified_fallback_recovery_rate_pct"] == 0.0


def test_inaccurate_final_response_does_not_count_as_verified_completion():
    class InaccurateResponseRunner(FakeLiveRunner):
        response_override = (
            "The weather in London is 20°C, Cloudy, with humidity at 68%."
        )

    evaluator = LiveRecoveryEvaluator(
        runner_factory=InaccurateResponseRunner,
        registry_factory=build_default_registry,
    )
    result = evaluator.run(runs=1)

    trial = result["trials"][0]
    assert trial["verified_fallback_recovery"] is True
    assert trial["final_response_verified"] is False
    assert trial["verified_task_completion_proxy"] is False
    assert result["verified_fallback_recovery_rate_pct"] == 100.0
    assert result["verified_task_completion_proxy_pct"] == 0.0


def test_live_recovery_evaluator_rejects_mock_provider():
    class MockRunner:
        provider_name = "mock"
        model = "mock"

        def __init__(self, registry):
            pass

    evaluator = LiveRecoveryEvaluator(
        runner_factory=MockRunner,
        registry_factory=build_default_registry,
    )

    try:
        evaluator.run(runs=1)
    except ValueError as exc:
        assert "requires the Ollama or OpenAI provider" in str(exc)
    else:
        raise AssertionError("Mock provider should have been rejected.")
