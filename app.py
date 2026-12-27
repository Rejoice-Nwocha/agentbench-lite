from __future__ import annotations

import json
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("AGENTBENCH_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="AgentBench Lite", page_icon="◈", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Playfair Display', serif !important; }
.block-container { padding-top: 2.2rem; max-width: 1240px; }
.eyebrow { letter-spacing: .16em; text-transform: uppercase; font: 11px 'DM Mono', monospace; color: #9a7654; }
.small-note { color: #777; font-size: .88rem; }
[data-testid="stMetric"] { background: rgba(150,130,110,.08); padding: 16px; border-radius: 10px; }
code, pre { font-family: 'DM Mono', monospace !important; }
</style>
<div class="eyebrow">AGENT EVALUATION LABORATORY · VOL. 001</div>
<h1 style="font-size:3.2rem; margin-bottom:0">AgentBench <span style="color:#a47b55">Lite.</span></h1>
<p class="small-note">A reproducible workspace for testing tool use, structured arguments and agent task completion.</p>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ◈ AgentBench Lite")
    provider_label = os.getenv("AGENTBENCH_PROVIDER", "mock").upper()
    st.caption(f"LOCAL {provider_label} ENVIRONMENT")
    page = st.radio(
        "Workspace",
        [
    "Overview",
    "Agent Playground",
    "Benchmark Results",
    "Robustness Lab",
    "Live Recovery Lab",
    "Tool Registry",
]
    )
    st.divider()
    st.caption(f"Build 0.5.0 · {provider_label} provider")


def api_get(path: str):
    return requests.get(f"{API_URL}{path}", timeout=10)


def api_post(path: str, payload: dict | None = None):
    return requests.post(f"{API_URL}{path}", json=payload, timeout=900)


def show_evaluation_summary(result: dict, heading: str):
    st.markdown(f"### {heading}")

    a, b, c = st.columns(3)
    a.metric("Pass rate", f"{result['pass_rate']}%")
    b.metric("Passed cases", f"{result['passed']} / {result['total_cases']}")
    c.metric("Average latency", f"{result['average_latency_ms']} ms")

    metric_df = pd.DataFrame([
        {"Metric": key.replace("_", " ").title(), "Score (%)": value}
        for key, value in result["metrics"].items()
    ])

    st.markdown("#### Evaluation scorecard")
    st.bar_chart(metric_df.set_index("Metric"))

    rows = [
        {
            "Case": case["case_id"],
            "Category": case["category"],
            "Passed": "PASS" if case["passed"] else "FAIL",
            "Score": f"{case['score_pct']}%",
            "Latency": f"{case['latency_ms']} ms",
        }
        for case in result["results"]
    ]

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("Inspect individual cases and execution traces"):
        for case in result["results"]:
            with st.expander(
                f"{case['case_id']} · {'PASS' if case['passed'] else 'FAIL'}"
            ):
                st.write(case["task"])
                st.json(case["scores"])
                st.write(case["response"])
                st.json(case["trace"])


if page == "Overview":
    st.markdown("## The experiment")
    st.write(
        "AgentBench Lite evaluates whether an agent can choose the right tool, "
        "provide accurate arguments, execute actions and return an answer "
        "that matches the task."
    )

    try:
        health = api_get("/health").json()
        tools = api_get("/tools").json()
        st.success(
            f"API connected · {health['mode'].upper()} mode · "
            f"{len(tools)} registered tools"
        )
    except requests.RequestException:
        st.error("API is not running. Start the FastAPI server first.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Registered tools", "02")
    c2.metric("Benchmark cases", "05")
    c3.metric(
        "Inference billing",
        "Local / free",
        help="Ollama runs locally; electricity and hardware are still used.",
    )

    st.markdown("### Evaluation dimensions")
    dimensions = pd.DataFrame({
        "Dimension": [
            "Tool selection",
            "Argument validity",
            "Argument accuracy",
            "Execution success",
            "Response match",
            "Task success",
        ],
        "What we inspect": [
            "Was the appropriate function selected?",
            "Did arguments satisfy the declared schema?",
            "Did the model pass the expected values?",
            "Did the function execute successfully?",
            "Did the answer contain expected information?",
            "Did the run satisfy all required checks?",
        ],
    })
    st.dataframe(dimensions, use_container_width=True, hide_index=True)

elif page == "Agent Playground":
    st.markdown("## Agent playground")
    st.caption(
        "Run tasks through the configured agent provider. "
        "Weather results are deterministic fixtures, not live forecasts."
    )

    task = st.text_area(
        "Give the agent a task",
        "Find the weather in Lagos and convert 25 Celsius to Fahrenheit.",
        height=110,
    )

    if st.button("Run agent", type="primary"):
        try:
            response = api_post("/run", {"task": task})
            response.raise_for_status()
            data = response.json()

            st.markdown("### Agent response")
            st.write(data["response"])

            a, b = st.columns(2)
            a.metric(
                "Tool calls",
                len([
                    event for event in data["trace"]
                    if event["event"] == "tool_call"
                ]),
            )
            b.metric("Latency", f"{data['latency_ms']} ms")

            st.markdown("### Execution trace")
            for event in data["trace"]:
                with st.expander(
                    f"Step {event['step']} · {event['event']} · "
                    f"{event.get('status', 'unknown')}",
                    expanded=True,
                ):
                    st.json(event)

            with st.expander("Raw run payload"):
                st.code(json.dumps(data, indent=2), language="json")

        except requests.RequestException as exc:
            st.error(f"Could not run agent: {exc}. Is the API running?")

elif page == "Benchmark Results":
    st.markdown("## Benchmark report")
    st.write(
        "Evaluate tool selection, argument accuracy, execution, "
        "response quality and repeatability."
    )

    try:
        health = api_get("/health").json()
        active_provider = health.get("provider", "unknown").upper()
        st.caption(f"Active API provider: {active_provider}")
    except requests.RequestException:
        active_provider = "UNKNOWN"
        st.error("Could not read API health. Check that the API is running.")

    runs = st.number_input(
        "Number of repeated runs",
        min_value=1,
        max_value=10,
        value=3,
        step=1,
        help="Each run executes all five benchmark cases.",
    )

    col1, col2, col3 = st.columns(3)

    if col1.button("Run single benchmark", type="primary"):
        try:
            response = api_post("/evaluate")
            response.raise_for_status()
            st.session_state["benchmark_result"] = response.json()
            st.session_state.pop("repeated_result", None)
            st.session_state.pop("comparison_result", None)
        except requests.RequestException as exc:
            st.error(f"Benchmark failed: {exc}")

    if col2.button("Run repeated evaluation"):
        try:
            response = api_post(
                "/evaluate/repeated",
                {"runs": int(runs)},
            )
            response.raise_for_status()
            st.session_state["repeated_result"] = response.json()
            st.session_state.pop("benchmark_result", None)
            st.session_state.pop("comparison_result", None)
        except requests.RequestException as exc:
            st.error(f"Repeated evaluation failed: {exc}")

    if col3.button("Compare providers"):
        try:
            response = api_post(
                "/evaluate/compare",
                {"runs": int(runs)},
            )
            response.raise_for_status()
            st.session_state["comparison_result"] = response.json()
            st.session_state.pop("benchmark_result", None)
            st.session_state.pop("repeated_result", None)
        except requests.RequestException as exc:
            st.error(f"Provider comparison failed: {exc}")

    result = st.session_state.get("benchmark_result")

    if result:
        show_evaluation_summary(result, "Single benchmark results")

    repeated = st.session_state.get("repeated_result")

    if repeated:
        st.markdown("### Repeated evaluation results")
        a, b, c = st.columns(3)
        a.metric("Average pass rate", f"{repeated['average_pass_rate']}%")
        b.metric(
            "Case consistency",
            f"{repeated['case_pass_consistency_pct']}%",
        )
        c.metric(
            "Average latency",
            f"{repeated['average_latency_ms']} ms",
        )

        st.markdown("#### Average evaluation metrics")
        repeated_df = pd.DataFrame([
            {"Metric": key.replace("_", " ").title(), "Score (%)": value}
            for key, value in repeated["average_metrics"].items()
        ])
        st.bar_chart(repeated_df.set_index("Metric"))

        st.markdown("#### Case-level consistency")
        st.dataframe(
            pd.DataFrame(repeated["case_consistency"]),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(f"Completed {repeated['runs_requested']} benchmark runs.")

        with st.expander("Inspect all repeated run results"):
            for index, run_result in enumerate(repeated["run_results"], start=1):
                with st.expander(f"Run {index}"):
                    show_evaluation_summary(run_result, f"Run {index}")

    comparison = st.session_state.get("comparison_result")

    if comparison:
        st.markdown("### Provider comparison")
        st.caption(
            f"Mock baseline versus {comparison['active_provider'].upper()} · "
            f"{comparison['runs_per_provider']} runs per provider"
        )

        mock = comparison["mock_baseline"]
        active = comparison["active_provider_results"]

        comparison_df = pd.DataFrame([
            {
                "Provider": "Mock baseline",
                "Average pass rate (%)": mock["average_pass_rate"],
                "Argument accuracy (%)": mock["average_metrics"].get(
                    "argument_accuracy", 0
                ),
                "Average latency (ms)": mock["average_latency_ms"],
                "Case consistency (%)": mock["case_pass_consistency_pct"],
            },
            {
                "Provider": comparison["active_provider"].upper(),
                "Average pass rate (%)": active["average_pass_rate"],
                "Argument accuracy (%)": active["average_metrics"].get(
                    "argument_accuracy", 0
                ),
                "Average latency (ms)": active["average_latency_ms"],
                "Case consistency (%)": active["case_pass_consistency_pct"],
            },
        ])

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### Pass-rate comparison")
        chart_df = comparison_df.set_index("Provider")[
            ["Average pass rate (%)", "Case consistency (%)"]
        ]
        st.bar_chart(chart_df)

        with st.expander("Inspect Mock baseline results"):
            st.json(mock)

        with st.expander("Inspect active provider results"):
            st.json(active)

        st.caption(
            "Mock is a deterministic rule-based baseline. "
            "Weather responses use fixed fixture data, not live forecasts."
        )


elif page == "Robustness Lab":
    st.markdown("## Robustness laboratory")
    st.write(
        "Evaluate whether the system detects injected tool-use, "
        "argument, execution and response-grounding failures."
    )

    st.warning(
        "This report uses nine controlled synthetic scenarios. "
        "It does not represent live-model reliability. "
        "Response grounding currently checks explicit temperature claims."
    )

    if st.button("Run robustness evaluation", type="primary"):
        try:
            response = api_post("/evaluate/robustness", {})
            response.raise_for_status()
            st.session_state["robustness_result"] = response.json()
        except requests.RequestException as exc:
            st.error(f"Robustness evaluation failed: {exc}")

    result = st.session_state.get("robustness_result")

    if result:
        st.markdown("### Evaluation summary")

        a, b, c = st.columns(3)
        a.metric("Detection rate", f"{result['detection_rate']}%")
        b.metric("Precision", f"{result['precision']}%")
        c.metric("Recall", f"{result['recall']}%")

        d, e, f = st.columns(3)
        d.metric("F1 score", f"{result['f1_score']}%")
        e.metric("Failures detected",
                 f"{result['failures_detected']} / {result['failure_scenarios']}")
        f.metric("False positives", result["false_positives"])

        st.markdown("### Scenario results")

        rows = [
            {
                "Scenario": item["scenario_id"],
                "Category": item["category"],
                "Expected failure": item["expected_failure"] or "None",
                "Detected": "YES" if item["failure_detected"] else "NO",
                "False positive": "YES" if item["false_positive"] else "NO",
                "Positive control": item["positive_control"],
            }
            for item in result["results"]
        ]

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("### Inspect individual scenarios")

        for item in result["results"]:
            status = "PASS" if (
                item["failure_detected"] or item["positive_control"]
            ) else "CHECK"

            with st.expander(
                f"{item['scenario_id']} · {status}"
            ):
                st.write(f"Category: {item['category']}")
                st.write(
                    f"Expected failure: {item['expected_failure'] or 'None'}"
                )
                st.write("Detected failures:")
                st.write(item["detected_failures"])
                st.write("Verified fallback details:")
                st.json({
                    "expected_city": item.get("fallback_city_expected"),
                    "observed_city": item.get("fallback_city_observed"),
                    "fallback_arguments_verified": item.get("fallback_arguments_verified"),
                    "fallback_output_verified": item.get("fallback_output_verified"),
                    "final_response_verified": item.get("final_response_verified"),
                    "verified_fallback_recovery": item.get("verified_fallback_recovery"),
                    "verified_task_completion_proxy": item.get("verified_task_completion_proxy"),
                })
                st.write("Retry attempts:")
                st.json(item.get("retry_attempts", []))
                st.write("Response:")
                st.write(item["response"])
                st.write("Individual checks:")
                st.json(item["checks"])

elif page == "Live Recovery Lab":
    st.markdown("## Live recovery laboratory")
    st.write(
        "Measure whether a live model can recover after a controlled tool failure. "
        "Each trial uses a fresh runner and registry."
    )
    st.warning(
        "This experiment injects a controlled failure into tool execution. "
        "Weather data remains deterministic fixture data, not a live forecast. "
        "Task completion is an observable proxy, not semantic correctness grading."
    )

    try:
        health = api_get("/health").json()
        active_provider = health.get("provider", "unknown").upper()
        st.caption(f"Active API provider: {active_provider}")
    except requests.RequestException:
        active_provider = "UNKNOWN"
        st.error("Could not read API health. Check that the API is running.")

    runs = st.slider("Number of live trials", min_value=1, max_value=10, value=3)
    failure_tool = st.selectbox("Tool to fail once", ["get_weather"])
    expected_fallback_city = st.text_input(
        "Expected fallback city",
        value="London",
        help="The retry must use this city to count as a verified fallback.",
    )
    task = st.text_area(
        "Recovery task",
        "Find the weather in Lagos. If the lookup fails, retry with London.",
        height=100,
    )

    if st.button("Run live recovery experiment", type="primary"):
        try:
            response = api_post(
                "/evaluate/recovery",
                {
                    "runs": int(runs),
                    "task": task,
                    "failure_tool": failure_tool,
                    "expected_fallback_city": expected_fallback_city,
                },
            )
            response.raise_for_status()
            st.session_state["live_recovery_result"] = response.json()
        except requests.RequestException as exc:
            st.error(f"Live recovery experiment failed: {exc}")

    result = st.session_state.get("live_recovery_result")
    if result:
        st.markdown("### Experiment summary")
        a, b, c = st.columns(3)
        a.metric("Recovery rate", f"{result['recovery_rate_pct']}%")
        b.metric(
            "Successful recoveries",
            f"{result['successful_recoveries']} / {result['failures_injected']}",
        )
        c.metric("Task completion proxy", f"{result['task_completion_proxy_pct']}%")

        d, e, f = st.columns(3)
        d.metric("Recovery attempts", result["recovery_attempts"])
        e.metric(
            "Average recovery latency",
            f"{result['average_recovery_latency_ms']} ms"
            if result["average_recovery_latency_ms"] is not None else "N/A",
        )
        f.metric(
            "Average total latency",
            f"{result['average_total_latency_ms']} ms"
            if result["average_total_latency_ms"] is not None else "N/A",
        )

        st.markdown("### Verified fallback checks")
        g, h, i = st.columns(3)
        g.metric(
            "Verified fallback recovery",
            f"{result['verified_fallback_recovery_rate_pct']}%",
        )
        h.metric(
            "Verified fallback recoveries",
            f"{result['verified_fallback_recoveries']} / {result['failures_injected']}",
        )
        i.metric(
            "Verified task completion",
            f"{result['verified_task_completion_proxy_pct']}%",
        )

        st.caption(
            f"Provider: {result['provider']} · Model: {result['model']} · "
            f"Trials: {result['runs_requested']}"
        )

        trial_rows = [
            {
                "Trial": item["trial"],
                "Failure injected": item["failure_injected"],
                "Recovery attempts": item["recovery_attempts"],
                "Recovered": item["recovery_success"],
                "Completion proxy": item["task_completed_proxy"],
                "Recovery latency (ms)": item["recovery_latency_ms"],
                "Total latency (ms)": item["total_latency_ms"],
            }
            for item in result["trials"]
        ]
        st.markdown("### Trial results")
        st.dataframe(
            pd.DataFrame(trial_rows),
            use_container_width=True,
            hide_index=True,
        )

        for item in result["trials"]:
            with st.expander(f"Trial {item['trial']} · {'RECOVERED' if item['recovery_success'] else 'NOT RECOVERED'}"):
                st.write("Model response:")
                st.write(item["response"])
                if item["run_error"]:
                    st.error(item["run_error"])
                st.write("Execution trace:")
                st.json(item["trace"])

        with st.expander("Methodology and limitations"):
            st.write(result["methodology"])

elif page == "Tool Registry":
    st.markdown("## Tool registry")
    st.write(
        "Tools expose a name, description and Pydantic-derived JSON schema. "
        "The registry validates arguments before execution."
    )

    try:
        for tool in api_get("/tools").json():
            with st.expander(tool["name"], expanded=True):
                st.write(tool["description"])
                st.json(tool["parameters"])
    except requests.RequestException:
        st.error("API is not running. Start the FastAPI server first.")

