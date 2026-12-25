# Chat Bridge — AI Workflow Orchestration & Recovery

Chat Bridge explores how complex workflows can survive interruptions, move between
AI systems, and produce verifiable results without repeating completed work.
Financial research is the flagship demonstration, not a restriction on the
underlying workflow engine.

The project has two separately demonstrated components: a manually initiated
cross-platform checkpoint relay (ChatGPT, Claude, Gemini, Grok and Muse) and this
autonomous, local Python execution engine. The engine is a standalone prototype;
it is not yet automatically triggered by the remote relay.

| Capability | Evidence |
| --- | --- |
| Persistence, duplicate prevention, concurrent claims and restart recovery | SQLite transactions, revision history and automated contention tests |
| Model orchestration | Live Qwen and Llama inference, validation and automatic fallback |
| Portable checkpointing | JSON export/import between separate databases, with digest checks and non-destructive revision forks |
| Domain flexibility | Portfolio analytics, market research and document quality templates |
| Reproducibility | 45 passing automated tests; fictional fixtures, no paid API required |

See [architecture and validation](architecture.md) for the design, trust
boundaries and limitations.

## Start locally (no paid services or third-party Python packages)

Requires Python 3.13 or another compatible modern Python 3 runtime.

```powershell
python -m unittest discover -s tests -v
python analytics.py data/synthetic_prices.csv --output report.json
Get-Content report.json
```

The CSV is fictional daily price data, not actual market data or a trading recommendation. The sample 60/40 weights and zero annual risk-free rate are demonstration assumptions only; annualization uses 252 periods. This short fixture is designed for repeatable testing, not meaningful estimates of real investment risk.

## Milestone 1

- Verify prices are positive and finite, columns and dates are valid, and dates are unique.
- Compute simple returns, cumulative returns, annualized volatility, annualized Sharpe ratio, maximum drawdown, benchmark beta and correlation using ordinary Python calculations.
- Generate a versioned JSON report suitable for subsequent checkpoint and validation tasks.
- Verified on Python 3.13.17: all six local unit tests passed; the synthetic fixture produced a JSON report with 11 return observations.

## Milestone 2 — Local autonomous workflow runner

No model API, cloud deployment or additional packages are required. Submit one
workflow and the runner executes input validation, portfolio analytics, independent
formula-based verification, and report assembly in order.

```powershell
python workflow.py start demo data/synthetic_prices.csv
python workflow.py inspect demo
```

To demonstrate a checkpoint interruption and restart, use a different workflow ID:

```powershell
python workflow.py start recovery-demo data/synthetic_prices.csv --stop-after 2
python workflow.py resume recovery-demo
python workflow.py inspect recovery-demo
```

The SQLite database persists the exact input bytes and SHA-256 digest, task results,
revision numbers and event history. Resuming does not require the original CSV.
Reusing a workflow ID with altered inputs is prohibited. SQLite transactions
serialize task claims; expiring ownership tokens prevent stale workers from
overwriting a newer result. Transient exceptions are retried up to three total
attempts by default, while persistent failures stop dependent stages.

The 15 automated tests cover calculations, malformed/duplicate input, independent
verification, idempotent runs, restart recovery, eight-way contention for a task,
expired leases, stale commits, retry exhaustion and concurrent independent workflows.
In the CLI demo, all four tasks committed once, 31/31 formula and metadata checks
passed, and the interrupted and uninterrupted runs produced identical reports.

Scope: this is local, sequential execution per workflow, not autonomous AI model
routing for the four-stage Python-only mode. Concurrent workflows are supported,
but long-running tasks may need lease renewal and remote model adapters will need
backoff and timeouts. Completion
is recorded once per task; the pure computation itself may run again after an
interruption. No external financial action is taken. Revision history tracks
commits; milestone 6 adds non-destructive restoration from earlier revisions.

## Milestone 3 — Autonomous model research review

The optional six-stage workflow uses a provider adapter for two additional tasks:
draft three finance research findings from verified numbers, then have a preferred
different model classify the same metrics independently. The router validates the
exact comparison directions and mandatory limitations, rejects inconsistent
responses, and tries an alternate provider. Outputs contain model identity, mode,
attempt order, elapsed time and token counts where available. Models cannot invent
numeric results or change the underlying report; Python remains authoritative.

The offline mock demo is runnable without any external installation:

```powershell
python workflow.py start mock-review data/synthetic_prices.csv --models mock
python workflow.py inspect mock-review
```

**Mocks are not actual AI inference and are explicitly labeled as such.** The
mock workflow successfully committed all six stages and passed 31/31 independent
financial checks. The full suite contains 24 passing tests as of 2026-12-25,
including provider outage fallback, incorrect-output rejection, model selection,
mandatory limitations, and a loopback structured-request test.

For live inference, install Ollama and download the two small local models:

```powershell
ollama pull qwen2.5:3b
ollama pull llama3.2:3b
python live_demo.py
```

The live adapter uses only the loopback Ollama endpoint, bounded output and a
model allowlist. No API key, paid requests, internet data transfer in inference,
or silent substitution of mock providers. Each failed/rejected provider is tried
once per task attempt, and a failed workflow cannot complete its final report.
The local models have been installed and a real end-to-end run was completed on
2026-12-25 with Qwen 2.5 3B and Llama 3.2 3B. The runner committed six stages and
passed 31/31 independent financial checks in 130.776 seconds. Qwen's initial
findings passed; Llama's review misclassified cumulative return and was rejected;
the router automatically switched back to Qwen, which provided a valid review.
This demonstrates real model execution, validation and failover. It does **not**
establish a successful independent cross-model review. See the sanitized
[`docs/live_test_summary.json`](live_test_summary.json) run evidence.

The monitored `live_demo.py` launcher requires NVIDIA telemetry and stops the
workflow at a conservative sampled 85 C cutoff, or if monitoring fails. It
requests that the two designated local models unload on cancellation/failure,
and records sampled temperatures and inference evidence in ignored `runs/`
files. This is a precautionary monitor, not a hardware protection guarantee;
short transients between samples may not be observed. If running on Windows in a
restricted terminal that cannot access Ollama's localhost server, run it instead
from the user's normal PowerShell without changing firewall settings.
The monitored live run reached a peak sampled temperature of 42 C and peak sampled
GPU utilization of 95%. The two telemetry parser tests bring the local automated
test suite to 26 passing tests.

## Milestone 4 — Market direction research experiment (offline prototype)

`market_research.py` evaluates regularized logistic regression on next-observed-
session direction for two synchronized price series labeled QQQ and SPY. These
ETFs are research proxies for Nasdaq-100 and S&P 500 exposure, not NQ or ES
futures. The models use lagged returns, trailing realized volatility and relative
momentum. Feature scaling and training only use observations with known outcomes;
the expanding walk-forward test refits on a preset schedule. The historical
positive-rate and always-up baselines, balanced accuracy, Brier score and log loss
make underperformance visible instead of assuming predictive power.

```powershell
python market_fixture.py data/private/synthetic_market.csv --observations 1000
python market_research.py data/private/synthetic_market.csv --test-start 2020-01-01 --output runs/synthetic_forecast.json
```

The deterministic seeded, fictional example completed 475 out-of-sample forecasts
for each proxy. Its logistic classifier underperformed the always-up accuracy
baseline for both series; no market performance can be inferred from this generated
fixture. Seven additional tests bring the suite to 33 passing tests, including
future-price leakage checks, label alignment, reproducibility and score correctness.

For private quantitative research, an Alpaca paper-only account with IEX market
data can supply the historical panel. `fetch_market_data.py` prompts for paper
API credentials locally without persisting them and makes a read-only historical
data request; never share credentials in chat, publish protected data, or place
trades. FRED is not suitable for this ML development use under its current terms.
The raw market data and real-data reports belong in ignored `data/private/` and
`runs/` folders. The public repository can reproduce tests with synthetic data.

## Milestone 5 — Reusable workflow templates

The engine now supports three registered workflow definitions (portfolio
analysis, market-direction forecasting, and document-structure quality review).
All share the same SQLite input snapshots, task registration, lease enforcement,
committed revisions, retries, restart recovery and audit history. Extending to a
new domain requires registering appropriate safe task handlers. This is not an
unrestricted agent that can execute arbitrary code or any conceivable task.

```powershell
python workflow.py start-market market-demo data/private/synthetic_market.csv --test-start 2020-01-01
python workflow.py inspect market-demo
python workflow.py start-document document-demo docs/development-log.md --required-heading "Milestone 1" --required-heading "Milestone 4 - Market direction research experiment (offline prototype)"
python workflow.py inspect document-demo
```

The market workflow adds explicit data-hash, observation-count, date-alignment,
fold chronology, baseline and score-bound checks. Model inference is currently
supported only by the portfolio template; the forecasting model is deterministic
Python. The 39-test suite includes non-financial domain reuse, resume without the
original input file, and rejection of unregistered workflow types.

## Milestone 6 - Portable checkpoints and versioned recovery

Stop a synthetic workflow halfway through, carry the checkpoint to a separate
SQLite database, and resume from the committed revision:

```powershell
python workflow.py --db source.sqlite3 start handoff data/synthetic_prices.csv --stop-after 2
python workflow.py --db source.sqlite3 export handoff checkpoint.json --confirm-shareable
python workflow.py --db target.sqlite3 import recovered checkpoint.json
python workflow.py --db target.sqlite3 resume recovered
python workflow.py --db target.sqlite3 resume recovered
python workflow.py --db source.sqlite3 fork handoff earlier --revision 1
python workflow.py --db source.sqlite3 resume earlier
```

Run once with fresh IDs, filenames and databases; exporting refuses to overwrite an
existing file. The restored workflow executes just its two remaining stages; a
second resume runs zero tasks. The earlier fork runs three stages while the
original stays at revision two. Tests also compare final reports with a clean,
uninterrupted run. The entire 45-test suite passed, and the command-line transfer
and fork were independently exercised with separate databases.

The versioned envelope contains input bytes, workflow configuration, completed
stage outputs and SHA-256 digests of the input and outputs. Import validates the
schema, template, completed prefix and digests before creating a new workflow
transactionally. These digests detect accidental changes, not malicious forgery
or identity. Only import trusted checkpoints; the envelope is not encrypted.
Export requires explicit confirmation that data and outputs are shareable, and
blocks the restricted market-data label. Do not export confidential documents,
credentials, proprietary results or market data; base64 is encoding, not encryption.
Use a local fork for private data. The portable format is not yet automatically
translated into the original remote MCP relay's checkpoint format.

## Future work (not implemented yet)

1. Document actual authorized market-data research privately; publish only independently reproducible synthetic demonstrations unless rights to share real-data-derived outputs are clarified.
2. Benchmark repeated live model runs and attempt successful distinct-model review; consider optional remote-provider adapters strictly within approved budgets.
3. Connect the remote relay to an authenticated execution trigger and add provider-specific timeout/backoff and persistent budget limits.
4. Benchmark repeated recovery and model runs, and build an optional workflow dashboard.

The original server remains in the separate `chat-bridge` project. Do not deploy experimental code or mix synthetic or live private internship records into a public repository.
