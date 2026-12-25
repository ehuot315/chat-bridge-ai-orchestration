# Chat Bridge — AI Workflow Orchestration & Recovery

**A checkpoint-driven workflow engine that preserves progress, coordinates AI models, and validates results across complex tasks.**

Built by Ethan Huot, an Economics and Applied Mathematics & Statistics student at Stony Brook University. Financial research is the flagship application; the workflow engine is reusable outside finance.

## Why Chat Bridge?

AI sessions can end unexpectedly, models can return incorrect results, and repeating a multi-stage workflow wastes time. Chat Bridge separates workflow state from execution so tasks can be resumed, transferred, verified, and retried without repeating already committed work.

This project consists of two independently demonstrated components:

- **Cross-platform relay:** manual checkpoint handoffs tested across ChatGPT, Claude, Gemini, Grok and Muse using a simulated application workflow. The original private relay is separate from this repository.
- **Local orchestration engine (this repository):** an autonomous Python/SQLite runner with registered workflows, portable checkpoints, and optional local AI model routing. The cloud relay does not automatically trigger this engine yet.

## Results at a glance

| Experiment | Verified result |
| --- | --- |
| Automated test suite | **45/45** passing locally |
| Manual cross-platform checkpoint test | **5 platforms**, 20/20 simulated content checks |
| Autonomous model-assisted portfolio run | **6/6 stages**, 31/31 financial checks; one launch |
| Real local model fallback | Llama review rejected; Qwen recovery accepted |
| Portable checkpoint demonstration | Restore 2 stages, execute 2 remaining; 0 on rerun |
| Workflow templates | Portfolio analytics, market forecasting, document quality |
| Historical research | Private historical QQQ/SPY ETF panel, 1,595 aligned daily observations; no market edge established |

The live model run completed in 130.776 seconds using Ollama and simulated portfolio data. It demonstrates validation and recovery from model error, not successful acceptance of a distinct-model review or proven multi-model accuracy improvement. See [sanitized run evidence](docs/live_test_summary.json) and [validation details](docs/architecture.md).

## Quickstart

Requires Python 3.13. The core uses the standard library only. No account, API key, trading account, GPU, or paid API is needed for the offline demo.

```bash
python demo.py
python -m unittest discover -s tests -v
```

The demo creates temporary databases and fictional data, transfers a checkpoint, branches from an earlier revision, verifies that a repeat run commits zero additional stages, exercises mock model roles, and runs both finance and document workflows. Mock model adapters are explicitly simulated, not real inference.

### Use cases

**Portfolio analytics:** Calculate returns, volatility, Sharpe ratio, drawdown, beta and correlation; verify calculations independently before assembling a report.

```bash
python workflow.py start portfolio data/synthetic_prices.csv
python workflow.py inspect portfolio
```

**Market-direction research:** Evaluate logistic regression on synthetic QQQ/SPY-like price series with chronological walk-forward validation, historical-rate and always-up baselines. Accuracy alone is not evidence of a trading strategy, and no trades are placed.

```bash
python market_fixture.py data/private/synthetic_market.csv --observations 1000
python workflow.py start-market market data/private/synthetic_market.csv --test-start 2020-01-01
python workflow.py inspect market
```

**Document quality:** Reuse the same engine to check whether a document includes required sections.

```bash
python workflow.py start-document document README.md --required-heading "Quickstart" --required-heading "Limitations"
python workflow.py inspect document
```

Run these CLI examples once with fresh workflow IDs. For explicit checkpoint export/import and revision branching, see the [development log](docs/development-log.md#milestone-6---portable-checkpoints-and-versioned-recovery).

## Architecture

```mermaid
flowchart TD
    A[Registered workflow] --> B[Task scheduler]
    B <-->|Claims, revisions, audit events| C[(SQLite)]
    B --> D[Deterministic computation]
    B --> E[Model role router]
    E --> F[Preferred model]
    E --> G[Alternate model]
    F --> H[Output validation]
    G --> H
    H -->|Rejected: fallback| E
    H -->|Accepted| B
    D --> B
    C <-->|Export / import / fork| I[Versioned checkpoint]
    B --> J[Verified report]
```

The engine uses database transactions, expiring task ownership tokens, input hashes, immutable committed results, retry limits and restart recovery. The model router separates numeric computation from AI-generated structured interpretation and can switch providers if a response fails validation. See [architecture and trust boundaries](docs/architecture.md).

## Optional live AI inference

With Ollama installed, download the two local models:

```bash
ollama pull qwen2.5:3b
ollama pull llama3.2:3b
```

On a system with NVIDIA monitoring, run `python live_demo.py` for the monitored live demonstration. It records sampled GPU telemetry and stops if monitoring fails or the sampled temperature reaches 85 °C. This is a precaution, not a hardware protection guarantee. The local run uses compute, storage and electricity but no paid model API calls. The default demo does not load models or require a GPU.

## Repository map

| File | Purpose |
| --- | --- |
| `workflow.py` | Scheduler, state store, retries, leases and CLI |
| `checkpoints.py` | Portable JSON serialization, integrity checks and revision forks |
| `model_routing.py` | Local and mock model adapters, role selection, validation and fallback |
| `workflow_templates.py` | Finance and document task definitions |
| `analytics.py` / `market_research.py` | Deterministic quantitative analytics and walk-forward research |
| `demo.py` / `tests/` | Reproducible offline demonstration and validation suite |
| `fetch_market_data.py` | Optional private, read-only historical data retrieval |
| `docs/` | Architecture, development log and sanitized test evidence |

## Limitations

- Cross-platform cloud handoffs are manually initiated; remote triggering and integration with the local executor are future work.
- Model review has been demonstrated for the portfolio template; additional domains require registered handlers and validators, not arbitrary task execution.
- Database coordination prevents duplicate committed task results, not exactly-once external side effects. No orders or application submissions are executed by this engine.
- Checkpoint files are plaintext. SHA-256 detects input/output corruption, not malicious forgery or sender identity. Only share non-sensitive, redistribution-approved data and import trusted files.
- The financial experiment is research, not a claim of profitable prediction. Private data, credentials, databases and private run outputs are excluded. Public tests use fictional data.
- Production-scale distributed execution, authenticated remote transport, persistent model budgets and repeated comparative model benchmarks remain future work.

## Further reading

- [Architecture and validation matrix](docs/architecture.md)
- [Detailed development history and commands](docs/development-log.md)
- [Sanitized live model run](docs/live_test_summary.json)
