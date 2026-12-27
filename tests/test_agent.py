from agentbench.agent.runner import AgentRunner
from agentbench.evaluation.evaluator import Evaluator, load_benchmark
from agentbench.tools.registry import build_default_registry


def test_weather_tool_call():
    result = AgentRunner(build_default_registry()).run("Find the weather in Lagos.")
    assert result["trace"][0]["tool_name"] == "get_weather"
    assert result["trace"][0]["status"] == "success"
    assert "30°C" in result["response"]


def test_temperature_conversion():
    result = AgentRunner(build_default_registry()).run("Convert 25 Celsius to Fahrenheit.")
    assert result["trace"][0]["output"]["fahrenheit"] == 77.0


def test_registry_rejects_invalid_arguments():
    registry = build_default_registry()
    try:
        registry.execute("get_weather", {})
    except ValueError as exc:
        assert "Invalid arguments" in str(exc)
    else:
        raise AssertionError("Invalid tool arguments should fail validation")


def test_benchmark_pass_rate():
    evaluator = Evaluator(AgentRunner(build_default_registry()))
    report = evaluator.run(load_benchmark())
    assert report["total_cases"] == 5
    assert report["pass_rate"] == 100.0
