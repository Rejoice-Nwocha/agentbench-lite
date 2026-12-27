from agentbench.robustness.evaluator import (
    RobustnessEvaluator,
    check_response_grounding,
)
from agentbench.robustness.scenarios import get_failure_scenarios


def test_all_injected_failures_are_detected():
    report = RobustnessEvaluator().run(get_failure_scenarios())

    assert report["total_scenarios"] == 7
    assert report["failures_detected"] == 7
    assert report["failures_missed"] == 0
    assert report["detection_rate"] == 100.0


def test_each_scenario_detects_its_expected_failure():
    evaluator = RobustnessEvaluator()

    for scenario in get_failure_scenarios():
        result = evaluator.evaluate_scenario(scenario)
        assert result["failure_detected"], scenario.scenario_id


def test_grounding_accepts_supported_temperature():
    trace = [{
        "event": "tool_call",
        "status": "success",
        "output": {"temperature_c": 30},
    }]

    assert check_response_grounding(
        "Lagos is currently 30 degrees Celsius.",
        trace,
    )


def test_grounding_rejects_unsupported_temperature():
    trace = [{
        "event": "tool_call",
        "status": "success",
        "output": {"temperature_c": 30},
    }]

    assert not check_response_grounding(
        "Lagos is currently 45 degrees Celsius.",
        trace,
    )


def test_grounding_rejects_temperature_without_evidence():
    assert not check_response_grounding(
        "Lagos is currently 30 degrees Celsius.",
        [],
    )


def test_grounding_allows_response_without_temperature_claim():
    assert check_response_grounding(
        "The weather conditions are partly cloudy.",
        [],
    )


def test_empty_scenario_list():
    report = RobustnessEvaluator().run([])

    assert report["total_scenarios"] == 0
    assert report["failures_detected"] == 0
    assert report["detection_rate"] == 0

def test_positive_controls_are_not_flagged():
    from agentbench.robustness.scenarios import get_positive_scenarios

    evaluator = RobustnessEvaluator()

    for scenario in get_positive_scenarios():
        result = evaluator.evaluate_scenario(scenario)
        assert not result["false_positive"], scenario.scenario_id


def test_fahrenheit_grounding_accepts_supported_value():
    trace = [{
        "event": "tool_call",
        "status": "success",
        "output": {"celsius": 25, "fahrenheit": 77},
    }]

    assert check_response_grounding(
        "25 Celsius is 77 degrees Fahrenheit.",
        trace,
    )


def test_fahrenheit_grounding_rejects_unsupported_value():
    trace = [{
        "event": "tool_call",
        "status": "success",
        "output": {"celsius": 25, "fahrenheit": 77},
    }]

    assert not check_response_grounding(
        "25 Celsius is 90 degrees Fahrenheit.",
        trace,
    )


def test_combined_report_calculates_precision_and_recall():
    from agentbench.robustness.scenarios import get_positive_scenarios

    scenarios = get_failure_scenarios() + get_positive_scenarios()
    report = RobustnessEvaluator().run(scenarios)

    assert report["true_negatives"] == 2
    assert report["false_positives"] == 0
    assert report["failures_detected"] == 7
    assert report["failures_missed"] == 0
    assert report["precision"] == 100.0
    assert report["recall"] == 100.0
    assert report["f1_score"] == 100.0
