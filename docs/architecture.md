# Architecture and validation

## Design objective

Keep workflow state independent of the chat session or model that executes a task.
This separates continuity, orchestration, and verification from individual model
capabilities. The economic/financial research examples exercise the core in a
domain where correct inputs, reproducibility and auditable results matter.

```mermaid
flowchart TD
    subgraph Relay[Remote relay - manual handoff]
        A[ChatGPT / Claude / Gemini / Grok / Muse]
        B[Shared checkpoint storage]
        A <-->|Save or load| B
    end
    subgraph Engine[Local autonomous execution engine]
        C[CLI / registered workflow template] --> D[SQLite task scheduler]
        D <-->|Input snapshot, leases, revisions, results| E[(Persistent state)]
        D --> F[Deterministic task handlers]
        D --> G[Model role router]
        G --> H[Preferred local model]
        G --> I[Alternate local model]
        H --> J[Structured output validation]
        I --> J
        J -->|Rejected: fallback| G
        J -->|Accepted| D
        F --> D
        E <-->|Export, import or local fork| K[Versioned JSON checkpoint]
        D --> L[Verified report]
    end
    B -.->|Future authenticated trigger, not implemented| C
```

The remote relay and the local engine were tested separately. Their formats and
execution pathways are not automatically integrated today. The local engine runs
through pending tasks after one launch; loading a remote checkpoint requires a
manual action on a compatible platform.

## State and recovery

1. Register an immutable input snapshot and a supported workflow definition under
   a unique ID.
2. Claim the next unfinished task inside a SQLite write transaction. A lease token
   and expiration identify the current worker.
3. Run a bounded task outside the transaction. Commit its output only if the lease
   is still valid; update the revision and event history in the same transaction.
4. Retry failures up to the configured limit. Block downstream stages on terminal
   failure. A subsequent worker can reclaim an expired lease.
5. Resume from the first unfinished task, or fork any committed revision to a new
   ID. A portable export captures a completed prefix, not in-progress leases.

This prevents duplicate committed results for the same workflow/task. It does not
guarantee exactly-once computation or external side effects. Handlers are designed
for local, repeatable computation, not placing orders or submitting applications.

## Model roles and complementary capabilities

The portfolio template calculates numerical results in Python, independently checks
the metrics, asks a model to draft structured observations, then prefers a different
model to review the same evidence. The validator checks both against verified
metrics and mandatory limitations. If a provider fails or returns an inconsistent
response, an alternate is attempted. Neither model controls the underlying numbers.

A live run demonstrated that a second model can be wrong and that deterministic
validation plus fallback can recover. It did not establish that two different models
consistently outperform one model, or prove a successful distinct-model review.
Future templates can assign other role-specific task handlers and validators.

## Validation matrix

| Experiment | Result | Interpretation |
| --- | --- | --- |
| Five-platform remote checkpoint relay | 20/20 simulated content checks | Manual sequential handoff; no independent provider identity attestation |
| Local unit/integration suite | 45/45 passed | Includes restart, contention, stale ownership, idempotency, portable transfer, tamper detection and financial correctness |
| Synthetic portfolio workflow | 31/31 financial checks | Numerical and metadata correctness for the test fixture, not investment performance |
| Live local AI workflow | 6/6 stages, 130.776 seconds | Single launch with actual local inference and fallback; synthetic data |
| Portable checkpoint CLI | Two stages restored, two executed, zero on rerun | Separate databases; no repeated committed stage |
| Earlier-revision CLI fork | One stage restored, three executed | Non-destructive local branch |
| Document quality template | Required-heading detection | Same state engine reused outside finance |
| Historical market-data workflow | Completed private research run | Baseline comparison and chronological evaluation; no predictive edge established, no orders submitted |

The live model experiment's shareable, synthetic-data evidence is available in
[`live_test_summary.json`](live_test_summary.json). The historical market dataset,
credentials and private derived reports are intentionally excluded. The original
remote-relay evidence includes private workflow context and is not part of this
public-ready source tree.

## Security and limitations

- Credentials are entered locally for optional read-only market data retrieval,
  not persisted to checkpoints or supplied to model prompts.
- Portable checkpoints are plaintext JSON with base64 input bytes. The SHA-256
  checks for input and outputs detect corruption, not malicious alteration by a
  sender who can also replace digests. The entire configuration is not signed.
  Import only trusted files; share only non-confidential, redistribution-approved
  data. The application blocks portable export/import of inputs explicitly labeled
  as restricted market data; it cannot detect all sensitive content automatically.
- Model routing uses an allowlisted loopback endpoint, structured outputs and
  deterministic checks. A model response alone is not evidence of correctness.
- SQLite coordination is appropriate for the local prototype; distributed remote
  execution, authenticated identities, encrypted checkpoint transport, production
  concurrency and persistent provider spending controls are outside the current
  validated scope.
- No paid API calls or trade execution are required. Optional local inference
  consumes compute resources and electricity; results depend on selected models.
