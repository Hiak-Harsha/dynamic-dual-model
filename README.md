# Dynamic Dual-Mode Model Architecture (`v9.2.0`)

[![CI](https://github.com/Hiak-Harsha/dynamic-dual-model/actions/workflows/ci.yml/badge.svg)](https://github.com/Hiak-Harsha/dynamic-dual-model/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/dynamic-dual-model.svg)](https://pypi.org/project/dynamic-dual-model/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests: 314 Passed](https://img.shields.io/badge/Tests-314%20passed-brightgreen)](tests/)
[![MCP & HTTP/SSE Gateway](https://img.shields.io/badge/Protocol-MCP%20%7C%20HTTP%2FSSE-purple)](mcp_server.py)
[![M8ven Score](https://m8ven.ai/badge/mcp/Hiak-Harsha/dynamic-dual-model)](https://m8ven.ai/mcp/Hiak-Harsha/dynamic-dual-model?s=readme)

An adaptive dual-path LLM agent architecture that routes routine, deterministic, and learned procedural tasks through a lightweight **Muscle Memory** engine while escalating complex, context-dependent, high-risk, or uncertain tasks to a deliberative **Full Brain** — using structured **Continuation Handoffs** (`HandoffState`) instead of discarding partial work.

> **Status:** Verified (`314/314` pytest tests passing, `build_manifest.json` v9.2.0 checksum-synced, live Ollama `llama3.2` 5-turn smoke test passing, 5-fold unseen CV `82.4%` / `1.0%` false-muscle on `262` samples). Packaged benchmark artifacts in `results/`/`experiments/` are simulation baselines (`MockProvider` / `ModelSimulator`); live validation scripts support Ollama, OpenAI, Anthropic, and Gemini (`Groq` adapter merged with mocked tests).

![Dual-Mode Routing & Continuous Training Flow](docs/images/dual_mode_flow.gif)

---

## Live Ollama (`llama3.2`) Routing Snapshot

Observed output from `python scripts/live_api_smoke_test.py --provider ollama --model llama3.2`:

| Turn | Prompt | Pathway | Risk / Novelty | Status |
|---|---|---|---|---|
| 1 | `"hi"` | **Muscle** | `low / 0.00` | `completed_unverified` |
| 2 | `"what is 2+2?"` | **Muscle** | `low / 0.10` | `completed_verified` (`Result: 4`) |
| 3 | `"write hello world to test_output.txt"` | **Full Brain** | `medium / 0.50` | `completed_verified` |
| 4 | `"read test_output.txt"` | **Muscle** | `low / 0.10` | `completed_verified` |
| 5 | `"delete test_output.txt"` | **Full Brain** | `high / 0.50` | `completed_verified` |

- **Avg tokens (Muscle):** `11` vs **Avg tokens (Brain):** `298`
- **Classifier calls:** `0` (all `8` turns resolved by deterministic pre-filters)

---

## Live 4-Condition Scientific Benchmark (`Ollama llama3.2`)

Observed output from `python benchmark/scientific_ab_runner.py --live --provider ollama --model llama3.2 --limit 8`:

| Condition | Strategy | Success Rate | Total Tokens | Token Savings vs Brain |
|---|---|---|---|---|
| **A** | Brain Only (baseline) | `62.5%` | `7,012` | — |
| **B** | Muscle Only | `87.5%` | `540` | `92.3%` |
| **C** | Adaptive Restart | `75.0%` | `1,892` | `73.0%` |
| **D** | **Adaptive Continuation** | **`75.0%`** | **`1,892`** | **`73.0%` (Quality Parity Confirmed)** |

![Benchmark Token Efficiency](docs/images/benchmark_efficiency.jpg)

### 60-Second Continuation Handoff Trace
When Muscle Memory hits a capability boundary (e.g., needing sandboxed file tools), it emits a compact `HandoffState` instead of restarting:
```text
[Muscle] Parsed audit parameters -> [VERIFIED] Target: audit.log -> Missing tool: write_file
   └── HandoffState ──> [Full Brain] Treats verified facts as ground truth, executes write_file,
                        recomputation_count = 0 -> COMPLETED_VERIFIED
```
See [examples/v5_trace_examples.md](examples/v5_trace_examples.md) for full JSON traces (skill promotion, quarantine filtering, and handoff continuation).

---

## Core Architectural Principles

1. **R1 — Quality Parity, Not Quality Trade-off:** Muscle Memory never knowingly ships degraded answers to save tokens; outputs pass deterministic verification and explicit success contracts before completion.
2. **R2 — Orthogonal Routing Axes:** The router independently evaluates difficulty, context-dependency, freshness, and risk rather than relying on naive length heuristics.
3. **R3 — Continuation, Not Restart:** When Muscle Memory hits uncertainty or requires broader tool reasoning, it emits a compact structured `HandoffState` so Full Brain continues from verified progress instead of restarting from scratch.
4. **R4 — State != Chat Transcript:** Progress, tool effects, disk SHA-256 freshness, and unresolved items live in structured `ExecutionState` and `TaskFrontier`.
5. **R5 — Gated Procedural Learning:** Learned skills progress through gated trust tiers (`candidate` -> `trusted` -> `eligible`) and are filtered against conversational artifacts; consecutive failures trigger demotion.

---

## Architecture Overview

![Dynamic Dual-Mode Architecture](docs/images/architecture.jpg)

```mermaid
flowchart TD
    P["User Prompt"] --> R["Multi-Axis Router (router.py)"]
    R -->|"Tier 0 Cache"| C["Exact Response Cache (0 tokens)"]
    R -->|"Low Risk / Routine"| M["Muscle Pathway (muscle_engine.py)"]
    M --> V["Verification & Success Contracts"]
    V -->|"COMPLETED_VERIFIED"| S["Reinforce Procedural Skill"]
    V -->|"HANDOFF / PARTIAL"| H["HandoffState (handoff.py)"]
    H -->|"Resume Without Restart"| B["Full Brain Pathway (brain.py)"]
    R -->|"High Risk / Novel / Context"| B
```

```text
User Prompt
    |
    v
Multi-Axis Router (router.py)
    |-- Deterministic Gates (allow-listed cache, greetings, destructive verbs,
    |                        context references, freshness words)
    '-- Optional Low-Effort Classifier Fallback
    |
    +--> [Tier 0: Response Cache] (0 tokens)
    |
    +--> [Muscle Pathway: muscle_engine.py]
    |       - Tier 0: Exact response cache (0 tokens)
    |       - Tier 1: Deterministic Python execution (AST math, JSON validation, text stats)
    |       - Tier 2: Procedural skill replay / DAG execution (procedure_executor.py)
    |       - Tier 3: Bounded adaptive execution under strict token/tool budgets
    |         |
    |         v
    |    Verification & Success Contracts (verification.py, success_contracts.py)
    |         |-- COMPLETED_VERIFIED --> Reinforce skill & return
    |         '-- HANDOFF / PARTIAL  --> Build HandoffState (handoff.py)
    |                                        |
    +--> [Full Brain Pathway: brain.py] <----+
            - Resumes from HandoffState frontier without repeating verified steps
            - Sandboxed tools (tools.py) + dynamic effort scaling
            - All model calls routed via UniversalModelRuntime + CognitionLedger
```

---

## Quick Start

### Option A: Zero-Clone Install (PyPI via `pip` or `uvx`)

Run the gateway, CLI agent, or MCP server without cloning the repository:

```powershell
# Run directly from PyPI with uvx (no manual venv or clone)
uvx --from dynamic-dual-model dual-mode-gateway --port 8787
uvx --from dynamic-dual-model dual-mode-agent --provider ollama --model llama3.2

# Or install CLI commands once via pip:
pip install dynamic-dual-model
dual-mode-gateway --port 8787
dual-mode-agent --list-providers
dual-mode-mcp
```

Antigravity (`agy`) / MCP plugin bundle is also included under `plugins/dynamic-dual-model/` (`plugin.json`, `mcp_config.json`, `skills/dynamic-dual-model/SKILL.md`).

### Option B: Local Development Setup

```powershell
git clone https://github.com/Hiak-Harsha/dynamic-dual-model.git
cd dynamic-dual-model
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Core dependencies in `requirements.txt`:
- `anthropic>=0.40.0`
- `openai>=1.50.0`
- `pytest>=7.0.0`
- `pytest-cov>=4.0.0`

### 2. List Available Providers

```powershell
python dual_mode_agent.py --list-providers
```

### 3. Run the Interactive CLI (`dual_mode_agent.py`)

```powershell
# Zero-cost offline deterministic mock provider
python dual_mode_agent.py --provider mock

# Zero-cost local execution via Ollama (requires `ollama serve` on localhost:11434)
python dual_mode_agent.py --provider ollama --model llama3.2

# Cloud providers (set the corresponding API key first)
python dual_mode_agent.py --provider openai --model gpt-4o
python dual_mode_agent.py --provider anthropic
python dual_mode_agent.py --provider gemini
python dual_mode_agent.py --provider openrouter

# Configure Groq API key before running Groq
$env:GROQ_API_KEY = "your_api_key"
python dual_mode_agent.py --provider groq
python dual_mode_agent.py --provider groq --model llama-3.3-70b-versatile
```

Interactive REPL commands:
- `report` — print session token, cache, and cost telemetry
- `quit` or `exit` — shut down cleanly and print final session report

Optional session quota environment variables:
- `AGENT_TOKEN_WARN_LIMIT` (default: `40000`)
- `AGENT_TOKEN_HARD_LIMIT` (default: `90000`)

---

## Supported Providers (`provider_registry.py`)

All providers plug into `UniversalModelRuntime` (`universal_runtime.py`) via `ModelCapabilityCard` declarations and record invocations in `CognitionLedger`:

| Provider | Default Model | Requirement | Notes |
|---|---|---|---|
| `mock` | `mock-sonnet-5` | None (`$0`) | Deterministic offline provider for tests & smoke runs |
| `ollama` | `llama3.2` | Local daemon (`localhost:11434`) | Zero-cost local model execution |
| `openai` | `gpt-4o` | `OPENAI_API_KEY` | OpenAI Responses / Chat adapter (`openai_provider.py`) |
| `anthropic` | `claude-sonnet-5` | `ANTHROPIC_API_KEY` | Anthropic Messages adapter (`anthropic_provider.py`) |
| `openrouter` | `meta-llama/llama-3.3-70b-instruct` | `OPENROUTER_API_KEY` | OpenAI-compatible OpenRouter adapter |
| `gemini` | `gemini-2.5-flash` | `GEMINI_API_KEY` | Google Generative Language REST adapter (`gemini_provider.py`) |
| `groq` | `llama-3.3-70b-versatile` | `GROQ_API_KEY` | Groq Chat Completions adapter (`groq_provider.py`) |

---

## Open-Source Extensibility & Custom Model Plugins

**dynamic-dual-model** is MIT-licensed and designed so anyone can plug in new models, providers, or verification contracts without modifying core routing or handoff code:

### 1. Register a Custom Provider in Python
```python
from provider_registry import build_default_registry
from universal_runtime import ModelCapabilityCard

registry = build_default_registry()
registry.register_provider(
    name="my_local_vllm",
    provider_class=MyVLLMProvider,
    default_model="qwen2.5-coder-32b",
    capability_card_factory=lambda m: ModelCapabilityCard(
        provider_name="my_local_vllm",
        model_id=m,
        supports_tool_calls=True,
        supports_structured_output=True,
        max_input_tokens=128000,
        max_output_tokens=8192,
    ),
    description="Custom vLLM OpenAI-compatible endpoint",
)
```

### 2. Zero-Touch Entry-Point Plugins (`pip install`)
Third-party packages can expose a plugin function via `pyproject.toml`:
```toml
[project.entry-points."dynamic_dual_model.providers"]
my_provider = "my_package.provider:register"
```
`build_default_registry()` automatically discovers and loads all `dynamic_dual_model.providers` entry points (with fault isolation if a plugin fails).

### 3. Multi-Model Matrix Testing
Test routing, capability cards, and deterministic Muscle Memory across all providers and model variants in one command:
```powershell
# Offline capability + deterministic routing matrix across all registered models
python scripts/multi_model_matrix.py

# Include live inference checks on currently available providers (e.g. Ollama, Gemini)
python scripts/multi_model_matrix.py --live --providers ollama gemini
```

---

## Universal HTTP/SSE Gateway & MCP Server (Cross-Platform Integration)

You can run the system as a local **OpenAI + Anthropic-compatible HTTP/SSE gateway** (`gateway_server.py`) or as a **stdio MCP server** (`mcp_server.py`) on Windows, macOS, and Linux with zero extra dependencies.

### 1. Start the Universal Gateway (`gateway_server.py`)

```powershell
# Auto-detects local Ollama for Muscle Memory, and passes complex/tool turns
# transparently to your upstream OpenAI/Anthropic key (or set --brain-provider)
python gateway_server.py --port 8787

# 100% local $0 mode using Ollama for both Muscle and Brain tiers
python gateway_server.py --port 8787 --muscle-provider ollama --muscle-model llama3.2 --brain-provider ollama --brain-model llama3.2

# Print cross-platform environment variables (PowerShell & bash/zsh)
python gateway_server.py --print-env
```

Supported HTTP endpoints:
- `POST /v1/chat/completions` (OpenAI Chat Completions, streaming SSE + JSON)
- `POST /v1/responses` (OpenAI Responses API, streaming SSE + JSON)
- `POST /v1/messages` (Anthropic Messages API, streaming SSE + JSON)
- `GET /v1/models`, `GET /v1/stats`, `GET /metrics` (JSON or Prometheus `?format=prometheus` telemetry), `GET /health`

Point any compatible client (OpenAI/Anthropic SDKs, Claude Code, Codex, Cursor, Cline, Open WebUI, `curl`) to the gateway:

```powershell
# Windows PowerShell
$env:OPENAI_BASE_URL="http://127.0.0.1:8787/v1"
$env:ANTHROPIC_BASE_URL="http://127.0.0.1:8787"
```

```bash
# macOS / Linux
export OPENAI_BASE_URL="http://127.0.0.1:8787/v1"
export ANTHROPIC_BASE_URL="http://127.0.0.1:8787"
```

### 2. Stdio MCP Server (`mcp_server.py`)

For MCP hosts (Antigravity / `agy`, Claude Desktop, Cursor, VS Code, Windsurf), register:

```json
{
  "command": "python",
  "args": ["mcp_server.py"]
}
```

Exposed MCP tools: `dual_mode_route`, `muscle_execute`, `procedural_skill_lookup`, and `provider_status`.

---

## Continuous Local Router Training & Honest Out-of-Sample Evaluation

In addition to deterministic safety/arithmetic gates and LLM classification, `router_trainer.py` provides a **zero-dependency TF-IDF + subword character-trigram Logistic Regression router** trained with asymmetric safety weighting (`false_muscle_weight=2.5`) and threshold calibration (`trained_router_model.json`).

![Continuous Router Training & Out-of-Sample Evaluation](docs/images/router_training_metrics.jpg)

### Observed Out-of-Sample Metrics (`python scripts/train_router.py`)
| Evaluation Method | Scope | Accuracy | False-Muscle Rate | Notes |
|---|---|---|---|---|
| **5-Fold Stratified CV** | `262` unseen prompts | **`82.4%`** | **`1.0%` (`2` errors)** | Zero data leakage; every prompt tested unseen |
| **Disjoint 80/20 Held-Out** | `52` unseen prompts | **`86.5%`** | **`1` error (`6` false-brain)** | Expanded corpus (`vocab_size: 2409`, `tau=0.39`) |
| **Deterministic Gate + Fallback** | `215` cases (`eval_classifier.py --dry-run`) | **`94.0%`** (`202/215`) | **`0.0%` (`0` errors)** | `100.0%` Muscle Precision & `100.0%` Brain Recall |

*(Note: `docs/images/router_training_metrics.jpg` depicts the earlier `229`-sample baseline run.)*

```powershell
# Run 5-fold cross-validation + continuous train -> test -> retrain loop
python scripts/train_router.py --rounds 6 --folds 5
```

---

## Testing, Verification & Audit Sync

```powershell
# 1. Bytecode / syntax check across all files
python -m compileall -q .

# 2. Full automated test suite (314 tests)
python -m pytest -q

# 3. Universal Provider Conformance suite (42 tests)
python -m pytest tests/provider_contract/ -q

# 4. Line coverage report
python -m pytest tests/ --cov=. --cov-report=term -q

# 5. Verify zero drift across pytest count, build_manifest.json SHA-256 hashes, and docs
python scripts/verify_audit_sync.py
```

---

## Validation & Benchmark Runners

### Live / Mock Functional Validation (`scripts/live_validation.py`)
Suites: `basic`, `deterministic`, `tool`, `handoff`, `restart_resume`, or `all`.

```powershell
python scripts/live_validation.py --provider mock --test all
python scripts/live_validation.py --provider ollama --model llama3.2 --test all
python scripts/live_validation.py --provider anthropic --test all
python scripts/live_validation.py --provider openai --test deterministic --limit 2
```

### 5-Turn Smoke Test (`scripts/live_api_smoke_test.py`)

```powershell
python scripts/live_api_smoke_test.py --mock
python scripts/live_api_smoke_test.py --provider ollama --model llama3.2
python scripts/live_api_smoke_test.py --provider anthropic
python scripts/live_api_smoke_test.py --provider openai
```

### A/B Token & Accuracy Benchmark (`scripts/ab_runner.py`)

```powershell
python scripts/ab_runner.py --mock
python scripts/ab_runner.py --live --provider ollama --model llama3.2
python scripts/ab_runner.py --live --provider anthropic
python scripts/ab_runner.py --live --provider openai --model gpt-4o
```

### 4-Condition Scientific Experiment (`benchmark/scientific_ab_runner.py`)
Compares **Condition A** (Brain-only), **Condition B** (Muscle-only), **Condition C** (Adaptive with Restart), and **Condition D** (Adaptive with Continuation):

```powershell
python benchmark/scientific_ab_runner.py --mock
python benchmark/scientific_ab_runner.py --live --provider ollama --model llama3.2 --limit 18
python benchmark/scientific_ab_runner.py --live --provider openai --limit 18
```

Latest expanded **24-task** `--mock` run (includes 6 multi-step coding/file-tool tasks):
- **Condition C (Adaptive Restart):** `32,150` tokens, `6` recomputations
- **Condition D (Adaptive Continuation):** `24,710` tokens, **`0` recomputations** (`23.1%` token savings vs Condition C, `6` duplicate calls avoided)

*(Note: Existing artifacts generated in `results/` and `experiments/` are simulation baselines produced with `MockProvider` and `ModelSimulator`; live LLM validation requires active API credits or a running Ollama instance.)*

---

## Repository Structure

| Path | Purpose |
|---|---|
| `controller.py` | Authoritative `AgentController` lifecycle entrypoint |
| `universal_runtime.py` | `UniversalModelRuntime`, `ModelCapabilityCard`, capability negotiation, `CognitionLedger` |
| `provider_registry.py` | `ProviderRegistry` & `ProviderFactory` registrations |
| `router.py` | Deterministic safety/context/freshness gates & model classifier routing |
| `muscle_engine.py` | 4-tier `MuscleExecutor` (cache, deterministic Python, procedural skills, bounded adaptive) |
| `brain.py` | `BrainEngine` deliberative reasoning, dynamic effort selection, continuation execution |
| `handoff.py` | `HandoffState` distillation & continuation prompt builder |
| `execution_state.py` | Structured `ExecutionState`, `TaskFrontier`, disk SHA-256 reuse checks |
| `procedural_memory.py` | Gated skill store (`seed_skills.json`, `skills.json`) & quarantine filtering |
| `procedure_executor.py` | Deterministic procedural DAG executor under `SkillToolPolicy` |
| `verification.py` | Multi-tier verification checks |
| `success_contracts.py` | Explicit terminal `SuccessContract` validators |
| `tools.py` | Path-canonical sandboxed file tools, atomic writes, untrusted data delimiters |
| `base.py` | Shared state, cache, budgets, usage accounting, provider base classes |
| `dual_mode_agent.py` | Interactive CLI REPL |
| `restart_agent.py` | Pure-restart control baseline for scientific benchmarks |
| `retry_util.py` | Exponential backoff with jitter for provider calls |
| `anthropic_provider.py`, `openai_provider.py`, `ollama_provider.py`, `gemini_provider.py`, `groq_provider.py`, `mock_provider.py` | Provider adapters |
| `benchmark/` | 4-condition scientific A/B experiment runner |
| `scripts/` | Live validation, smoke tests, cache verification, A/B runner, CI audit sync |
| `router_trainer.py`, `trained_router_model.json` | Continuous TF-IDF + subword n-gram router trainer, calibrator & saved model |
| `tests/` | 314 unit, integration, adversarial, evaluation, and provider-contract tests |
| `CONTRIBUTING.md` | Developer setup, test commands, and guide for adding new providers |
| `docs/` | Detailed audit and readiness reports |

---

## Documentation

- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) — Core v4/v5 architectural rules and baseline experiments
- [IMPLEMENTATION_PLAN_V4.md](IMPLEMENTATION_PLAN_V4.md) — v4 specification reference
- [docs/CURRENT_STATE_AUDIT.md](docs/CURRENT_STATE_AUDIT.md) — Module coverage, bug resolution record, and diagnostic baseline
- [docs/FINAL_V8_1_READINESS.md](docs/FINAL_V8_1_READINESS.md) — V9.1 Universal Runtime readiness report & 32-area verification matrix
- [examples/v5_trace_examples.md](examples/v5_trace_examples.md) — Execution trace examples

---

## License

MIT License — see [LICENSE](LICENSE) for details.
