import os
from statistics import mean

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agentbench.agent.factory import build_runner
from agentbench.agent.runner import AgentRunner
from agentbench.evaluation.evaluator import Evaluator, load_benchmark
from agentbench.tools.registry import build_default_registry
from agentbench.robustness.evaluator import RobustnessEvaluator
from agentbench.robustness.live_recovery import LiveRecoveryEvaluator
from agentbench.robustness.scenarios import (
    get_failure_scenarios,
    get_positive_scenarios,
)
registry = build_default_registry()
provider = os.getenv("AGENTBENCH_PROVIDER", "mock").strip().lower()

app = FastAPI(
    title="AgentBench Lite API",
    version="0.5.0",
    description="Agent execution, tool calling and repeatable evaluation API",
)

try:
    runner = build_runner(registry)
    startup_error = None
except RuntimeError as exc:
    runner = None
    startup_error = str(exc)

evaluator = Evaluator(runner) if runner else None


class RunRequest(BaseModel):
    task: str = Field(min_length=3, max_length=1000)


class EvaluationRequest(BaseModel):
    runs: int = Field(default=3, ge=1, le=10)


class LiveRecoveryRequest(BaseModel):
    runs: int = Field(default=3, ge=1, le=10)
    task: str = Field(default="Find the weather in Lagos. If the lookup fails, retry with London.", min_length=3, max_length=1000)
    failure_tool: str = Field(default="get_weather", min_length=1, max_length=100)
    expected_fallback_city: str = Field(default="London", min_length=1, max_length=100)


def repeat_evaluation(
    selected_evaluator: Evaluator,
    cases: list[dict],
    runs: int,
) -> dict:
    run_results = [
        selected_evaluator.run(cases)
        for _ in range(runs)
    ]

    case_frequencies = {}

    for run_result in run_results:
        for case in run_result["results"]:
            case_id = case["case_id"]
            case_frequencies.setdefault(case_id, []).append(
                int(case["passed"])
            )

    case_consistency = [
        {
            "case_id": case_id,
            "pass_frequency_pct": round(mean(outcomes) * 100, 1),
            "passes": sum(outcomes),
            "runs": len(outcomes),
        }
        for case_id, outcomes in case_frequencies.items()
    ]

    all_metric_names = run_results[0]["metrics"].keys()

    average_metrics = {
        name: round(
            mean(result["metrics"][name] for result in run_results),
            1,
        )
        for name in all_metric_names
    }

    return {
        "runs_requested": runs,
        "average_pass_rate": round(
            mean(result["pass_rate"] for result in run_results),
            1,
        ),
        "average_latency_ms": round(
            mean(result["average_latency_ms"] for result in run_results),
            3,
        ),
        "case_pass_consistency_pct": round(
            mean(item["pass_frequency_pct"] for item in case_consistency),
            1,
        ) if case_consistency else 0,
        "average_metrics": average_metrics,
        "case_consistency": case_consistency,
        "run_results": run_results,
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok" if runner else "configuration_error",
        "provider": provider,
        "mode": provider,
        "version": "0.5.0",
        "detail": startup_error or "Agent runner ready",
    }


@app.get("/tools")
def tools() -> list[dict]:
    return registry.describe()


@app.post("/run")
def run_agent(request: RunRequest) -> dict:
    if runner is None:
        raise HTTPException(
            status_code=503,
            detail=startup_error or "Agent runner unavailable",
        )
    return runner.run(request.task)


@app.get("/benchmark")
def get_benchmark() -> list[dict]:
    return load_benchmark()


@app.post("/evaluate")
def evaluate() -> dict:
    if evaluator is None:
        raise HTTPException(
            status_code=503,
            detail=startup_error or "Evaluator unavailable",
        )

    try:
        return evaluator.run(load_benchmark())
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/evaluate/repeated")
def evaluate_repeated(request: EvaluationRequest) -> dict:
    if evaluator is None:
        raise HTTPException(
            status_code=503,
            detail=startup_error or "Evaluator unavailable",
        )

    try:
        return repeat_evaluation(
            evaluator,
            load_benchmark(),
            request.runs,
        )
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/evaluate/compare")
def evaluate_compare(request: EvaluationRequest) -> dict:
    if evaluator is None:
        raise HTTPException(
            status_code=503,
            detail=startup_error or "Evaluator unavailable",
        )

    try:
        cases = load_benchmark()

        mock_runner = AgentRunner(registry)
        mock_evaluator = Evaluator(mock_runner)

        mock_results = repeat_evaluation(
            mock_evaluator,
            cases,
            request.runs,
        )

        active_results = repeat_evaluation(
            evaluator,
            cases,
            request.runs,
        )

        return {
            "active_provider": provider,
            "runs_per_provider": request.runs,
            "mock_baseline": mock_results,
            "active_provider_results": active_results,
        }

    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

@app.post("/evaluate/robustness")
def evaluate_robustness() -> dict:
    try:
        scenarios = (
            get_failure_scenarios()
            + get_positive_scenarios()
        )

        evaluator = RobustnessEvaluator()
        return evaluator.run(scenarios)

    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

@app.post("/evaluate/recovery")
def evaluate_recovery(request: LiveRecoveryRequest) -> dict:
    if provider not in {"ollama", "openai"}:
        raise HTTPException(
            status_code=400,
            detail="Live recovery requires AGENTBENCH_PROVIDER=ollama or openai.",
        )

    try:
        experiment = LiveRecoveryEvaluator()
        return experiment.run(
            runs=request.runs,
            task=request.task,
            failure_tool=request.failure_tool,
            expected_fallback_city=request.expected_fallback_city,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

