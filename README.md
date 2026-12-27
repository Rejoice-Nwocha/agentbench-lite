# AgentBench Lite

**A lightweight, reproducible evaluation lab for AI agents, tool calling, and recovery behaviour.**

AgentBench Lite is an experimental framework for evaluating how AI agents select tools, generate structured arguments, execute tool calls, respond to tool failures, and produce task-related answers.

It combines deterministic benchmark scenarios with model-driven execution through local and hosted providers. A FastAPI backend exposes the evaluation functionality, while a Streamlit dashboard provides an interface for running experiments and inspecting results.

**Current version:** 0.5.0  
**Project status:** Research and portfolio prototype

---

## 1. Core capabilities

- **Multiple agent providers:** deterministic Mock, local Ollama, and hosted OpenAI.
- **Tool registry:** registered tools expose structured argument schemas.
- **Argument validation:** Pydantic validates tool arguments before execution.
- **Execution tracing:** records tool calls, arguments, results, execution status, and latency.
- **Benchmark evaluation:** measures tool selection, argument validity, execution success, response matching, and task success.
- **Repeated evaluations:** run multiple trials to examine consistency.
- **Provider comparison:** compare supported providers using the evaluation framework.
- **Robustness evaluation:** test agent behaviour under controlled tool failure scenarios.
- **Live Recovery Lab:** evaluate model-driven recovery after an injected tool failure.
- **Verified recovery metrics:** distinguish successful fallback execution from fallback arguments and final-response checks.
- **API and dashboard:** FastAPI backend and Streamlit interface.

## 2. Architecture

```text
                   User Task
                       |
                       v
                Agent Provider
              /       |        \
           Mock     Ollama    OpenAI
              \       |        /
                       |
                       v
                  Tool Calling
                       |
                       v
                 Tool Registry
                       |
                       v
               Pydantic Validation
                       |
                       v
                  Tool Executor
                       |
                       v
                 Tool Result
                       |
                       v
                Agent Response
                       |
                       v
                Evaluation Engine
                       |
             +---------+----------+
             |                    |
             v                    v
        Execution Trace       Evaluation Metrics
             |                    |
             +---------+----------+
                       |
                       v
                 FastAPI Backend
                       |
                       v
               Streamlit Dashboard
```

The project separates agent execution, tool registration, evaluation, robustness testing, API functionality, and dashboard presentation.

This makes it possible to evaluate different providers using a shared tool and evaluation framework.

## 3. Supported providers

| Provider | Description |
|---|---|
| `mock` | Deterministic local execution for repeatable baseline tests. |
| `ollama` | Local model-driven tool calling through Ollama's OpenAI-compatible API. |
| `openai` | Hosted model-driven tool calling using the OpenAI API. |

The model-driven providers generate tool calls and arguments. AgentBench validates arguments, executes registered tools, returns tool results to the model, and records execution traces.

Provider configuration is controlled through environment variables:

| Variable | Purpose |
|---|---|
| `AGENTBENCH_PROVIDER` | Provider selection. |
| `AGENTBENCH_MODEL` | Model identifier. |
| `AGENTBENCH_BASE_URL` | Optional provider API endpoint. |
| `OPENAI_API_KEY` | API key for hosted OpenAI usage. |

## 4. Installation

### Requirements

- Python 3.10 or later
- pip
- Git
- Ollama for local model execution, if using that provider
- An OpenAI API key if using the hosted provider

### Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
& "$HOME\.venv\Scripts\Activate.ps1"
```

Install the project and development dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -e ".[openai,dev]"
```

The `openai` optional dependency supplies the compatible Python client used by the Ollama and OpenAI adapters. Selecting Ollama directs requests to the configured local endpoint.

## 5. Running with Ollama

Install Ollama from:

https://ollama.com/download

Download a model:

```powershell
ollama pull qwen2.5:3b
ollama list
```

Keep the Ollama service running.

### Start the API

In the first PowerShell terminal:

```powershell
cd "path\to\agentbench-lite"
& "$HOME\.venv\Scripts\Activate.ps1"

$env:AGENTBENCH_PROVIDER = "ollama"
$env:AGENTBENCH_MODEL = "qwen2.5:3b"
$env:AGENTBENCH_BASE_URL = "http://127.0.0.1:11434/v1"

python -m uvicorn agentbench.api.main:app --host 127.0.0.1 --port 8001
```

### Start the dashboard

In a second PowerShell terminal:

```powershell
cd "path\to\agentbench-lite"
& "$HOME\.venv\Scripts\Activate.ps1"

$env:AGENTBENCH_API_URL = "http://127.0.0.1:8001"

python -m streamlit run app.py --server.port 8502
```

Open:

- Dashboard: http://localhost:8502
- API: http://127.0.0.1:8001
- API documentation: http://127.0.0.1:8001/docs

These commands use the ports configured in the development environment. If you choose different ports, update the dashboard API URL accordingly.

## 6. Using the OpenAI provider

Set the provider and credentials in the PowerShell terminal used to start the API:

```powershell
$env:AGENTBENCH_PROVIDER = "openai"
$env:AGENTBENCH_MODEL = "YOUR_MODEL_NAME"
$env:OPENAI_API_KEY = "YOUR_API_KEY"

python -m uvicorn agentbench.api.main:app --host 127.0.0.1 --port 8001
```

Use a model that supports the tool-calling interface implemented by the project.

Never commit API keys, place them in source code, or expose them in screenshots or public repositories.

## 7. Evaluation methodology

The benchmark includes deterministic cases covering:

- Tool selection
- Argument accuracy
- Multi-step execution

The evaluation engine measures five dimensions:

| Metric | What it measures |
|---|---|
| Tool selection | Whether the agent selects the expected tool sequence. |
| Argument validity | Whether tool arguments pass the registered schema validation. |
| Execution success | Whether the expected tools execute successfully. |
| Response matching | Whether the final response contains expected terms. |
| Task success | Whether all required evaluation checks pass. |

The benchmark currently contains five predefined cases, including weather lookup, temperature conversion, and a combined multi-step task.

These checks provide observable evaluation signals. They do not constitute independent semantic grading or guarantee that a response is factually correct.

## 8. Live Recovery Lab

The Live Recovery Lab evaluates an agent's response to a controlled tool failure.

A trial deliberately injects a failure into a selected tool. The agent is then evaluated on whether it can recover using an expected fallback.

The evaluator records information including:

- Initial tool failure
- Retry attempts
- Recovery tool call
- Expected and observed fallback arguments
- Fallback execution result
- Final response
- Recovery latency
- Total execution latency

### Verified recovery measurements

The evaluator distinguishes several outcomes:

**Recovery rate:** whether the agent successfully recovers from the injected failure.

**Verified fallback recovery:** whether the expected fallback arguments and fallback output are verified.

**Verified task completion proxy:** whether the final response passes the implemented observable content checks.

The final-response checks use heuristic content matching. They are not an independent semantic judge.

A successful fallback tool call does not automatically establish that the final response is accurate.

## 9. Initial recovery experiment

A preliminary experiment was conducted using:

| Configuration | Value |
|---|---|
| Provider | Ollama |
| Model | Qwen 2.5 3B |
| Trials | 10 |
| Tool under controlled failure | `get_weather` |
| Initial requested city | Lagos |
| Expected fallback city | London |
| Failure condition | One controlled tool failure per trial |

### Observed results

| Metric | Result |
|---|---:|
| Successful recoveries | 10 / 10 |
| Recovery rate | 100% |
| Verified fallback recoveries | 10 / 10 |
| Verified fallback recovery rate | 100% |
| Verified task completion proxy | 100% |
| Average recovery latency | 3,785.281 ms |
| Average total latency | 13,660.688 ms |

In the observed successful traces, the agent encountered the controlled failure on the Lagos lookup, retried with London, and returned the expected fixture response.

### Important experimental limitations

These results represent one controlled scenario, one model, one tool, and one fallback configuration.

The weather tool returns deterministic fixture data. It does not retrieve a live weather forecast.

The task-completion metric is an observable content-matching proxy, not independent semantic evaluation.

A 10-trial result is an initial experimental observation, not evidence of general agent reliability or production readiness. Further experiments should examine different failure types, tools, models, fallback strategies, and task complexity.

## 10. API endpoints

The core API includes:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Health and provider information. |
| GET | `/tools` | Registered tool definitions and schemas. |
| POST | `/run` | Execute an agent task. |
| GET | `/benchmark` | Retrieve benchmark cases. |
| POST | `/evaluate` | Run the benchmark evaluation. |

API documentation is available through FastAPI's interactive documentation at `/docs`.

## 11. Running tests

Run the test suite from the project root:

```powershell
python -m pytest -q
```

The tests cover the agent, tool execution, provider adapters, robustness evaluation, and Live Recovery Lab behaviour.

The provider adapter tests use controlled test clients where applicable; passing tests does not require a live model call for every test.

## 12. Repository structure

```text
agentbench-lite/
│
├── agentbench/
│   ├── agent/
│   │   ├── factory.py
│   │   ├── runner.py
│   │   ├── ollama_runner.py
│   │   └── openai_runner.py
│   │
│   ├── api/
│   │   └── main.py
│   │
│   ├── evaluation/
│   │   └── evaluator.py
│   │
│   ├── robustness/
│   │   ├── evaluator.py
│   │   ├── live_recovery.py
│   │   ├── recovery.py
│   │   └── scenarios.py
│   │
│   └── tools/
│       └── registry.py
│
├── data/
│   └── benchmark.json
│
├── tests/
│   ├── test_agent.py
│   ├── test_live_recovery.py
│   ├── test_live_recovery_evaluator.py
│   ├── test_ollama_runner.py
│   ├── test_openai_runner.py
│   └── test_robustness.py
│
├── app.py
├── .env.example
├── .gitignore
├── Makefile
├── pyproject.toml
└── README.md
```

## 13. Safety and scope

The registered tools are deliberately limited to low-risk operations, including deterministic sample weather lookup and temperature conversion.

The project is an evaluation prototype, not a production agent deployment framework.

Tools that send messages, spend money, delete information, or modify external systems would require explicit authorization, appropriate validation, and confirmation controls before execution.

Never expose credentials or private configuration files in a public repository.

## 14. Future research directions

Potential areas for further development include:

- [ ] Broader benchmark coverage and more complex tasks.
- [ ] Repeated testing across multiple models and providers.
- [ ] Recovery testing with different tool failure conditions.
- [ ] Invalid argument and unavailable-tool scenarios.
- [ ] More complex multi-tool recovery sequences.
- [ ] Independent semantic evaluation of final responses.
- [ ] Human evaluation and review.
- [ ] Exportable experiment reports and persistent run history.

## 15. Project positioning

AgentBench Lite demonstrates practical work in:

- Python application engineering
- LLM tool calling and provider integration
- Structured data and Pydantic validation
- FastAPI backend development
- Streamlit dashboard development
- Benchmark and evaluation design
- Controlled robustness experiments
- Test automation and reproducibility

The project's emphasis is on making agent behaviour observable and evaluation claims transparent, including the limitations of the metrics used.

---

**AgentBench Lite v0.5.0**  
*An experimental evaluation lab for AI agents and tool-calling systems.*
