"""Local Chat Bridge financial workflow runner. No cloud or AI API required.

The database is authoritative: it stores input snapshots, task leases, committed
outputs and an append-only event history. Computations may be retried, but only
the current lease owner can commit a result. Tasks must have no external side
effects; an execution lease does not guarantee exactly-once external actions.
"""

import argparse
import hashlib
import io
import json
import math
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from analytics import analyze, read_prices
from model_routing import execute_model_stage
from workflow_templates import execute_template_stage, template_stages


STAGES = ("validate_input", "calculate_metrics", "verify_metrics", "assemble_report")
MODEL_STAGES = STAGES[:-1] + ("draft_findings", "review_findings", STAGES[-1])
SCHEMA = """
CREATE TABLE IF NOT EXISTS workflows (
    id TEXT PRIMARY KEY, config TEXT NOT NULL, input_csv BLOB NOT NULL,
    input_sha256 TEXT NOT NULL, created_at REAL NOT NULL,
    revision INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS tasks (
    workflow_id TEXT NOT NULL REFERENCES workflows(id), position INTEGER NOT NULL,
    name TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending'
        CHECK(status IN ('pending','running','done','failed')),
    attempts INTEGER NOT NULL DEFAULT 0, lease_until REAL, lease_token TEXT,
    output TEXT, error TEXT,
    PRIMARY KEY(workflow_id, position), UNIQUE(workflow_id, name)
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, workflow_id TEXT NOT NULL REFERENCES workflows(id),
    at REAL NOT NULL, event TEXT NOT NULL, task TEXT, detail TEXT NOT NULL
);
"""


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def stage_names(config):
    mode=config.get("model_mode","none")
    if mode not in {"none","mock","ollama"}:
        raise ValueError("Unknown model mode")
    template=template_stages(config)
    if template is not None and mode!="none":
        raise ValueError("Model review is not yet implemented for this template")
    return template or (STAGES if mode=="none" else MODEL_STAGES)


class LeaseConflict(RuntimeError):
    pass


class Store:
    def __init__(self, path, max_attempts=3, lease_seconds=30):
        if max_attempts < 1 or lease_seconds <= 0:
            raise ValueError("Retry budget and lease duration must be positive")
        self.path = str(path)
        self.max_attempts = max_attempts
        self.lease_seconds = lease_seconds
        with self.connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self, write=False):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _event(db, workflow_id, name, task=None, detail=None):
        db.execute("INSERT INTO events(workflow_id,at,event,task,detail) VALUES(?,?,?,?,?)",
                   (workflow_id, time.time(), name, task, encode(detail or {})))

    def create(self, workflow_id, csv_bytes, config):
        if not isinstance(workflow_id, str) or not workflow_id.strip():
            raise ValueError("Workflow id must not be empty")
        stages = stage_names(config)
        digest, canonical = sha256(csv_bytes), encode(config)
        with self.connect(write=True) as db:
            row = db.execute("SELECT config,input_sha256 FROM workflows WHERE id=?", (workflow_id,)).fetchone()
            if row:
                if (row["config"], row["input_sha256"]) != (canonical, digest):
                    raise ValueError("Workflow id is already bound to a different input or configuration")
                return False
            db.execute("INSERT INTO workflows(id,config,input_csv,input_sha256,created_at) VALUES(?,?,?,?,?)",
                       (workflow_id, canonical, csv_bytes, digest, time.time()))
            db.executemany("INSERT INTO tasks(workflow_id,position,name) VALUES(?,?,?)",
                           [(workflow_id, i, name) for i, name in enumerate(stages)])
            self._event(db, workflow_id, "created", detail={"input_sha256": digest})
            return True

    def claim(self, workflow_id, now=None):
        now = time.time() if now is None else now
        with self.connect(write=True) as db:
            if not db.execute("SELECT 1 FROM workflows WHERE id=?", (workflow_id,)).fetchone():
                raise KeyError(workflow_id)
            row = db.execute("SELECT * FROM tasks WHERE workflow_id=? AND status!='done' ORDER BY position LIMIT 1",
                             (workflow_id,)).fetchone()
            if not row:
                return {"status": "complete"}
            if row["status"] == "failed":
                return {"status": "failed", "task": row["name"], "error": row["error"]}
            if row["status"] == "running" and row["lease_until"] > now:
                return {"status": "busy", "task": row["name"]}
            expired = row["status"] == "running"
            if expired:
                self._event(db, workflow_id, "lease_expired", row["name"], {"attempt": row["attempts"]})
            if row["attempts"] >= self.max_attempts:
                message = "Retry budget exhausted after expired lease" if expired else "Retry budget exhausted"
                db.execute("UPDATE tasks SET status='failed',lease_until=NULL,lease_token=NULL,error=? WHERE workflow_id=? AND position=?",
                           (message, workflow_id, row["position"]))
                self._event(db, workflow_id, "failed", row["name"], {"error": message})
                return {"status": "failed", "task": row["name"], "error": message}
            token, attempts = str(uuid.uuid4()), row["attempts"] + 1
            db.execute("UPDATE tasks SET status='running',attempts=?,lease_token=?,lease_until=?,error=NULL WHERE workflow_id=? AND position=?",
                       (attempts, token, now + self.lease_seconds, workflow_id, row["position"]))
            self._event(db, workflow_id, "claimed", row["name"], {"attempt": attempts, "recovered_expired_lease": expired})
            return {"status": "claimed", "task": row["name"], "token": token, "attempt": attempts}

    @staticmethod
    def _lease(db, workflow_id, task, token, now):
        row = db.execute("SELECT * FROM tasks WHERE workflow_id=? AND name=?", (workflow_id, task)).fetchone()
        if not row or row["status"] != "running" or row["lease_token"] != token or row["lease_until"] <= now:
            raise LeaseConflict("Task lease expired, changed ownership or was already completed")
        return row

    def commit(self, workflow_id, task, token, output, now=None):
        now = time.time() if now is None else now
        serialized = encode(output)
        with self.connect(write=True) as db:
            self._lease(db, workflow_id, task, token, now)
            db.execute("UPDATE tasks SET status='done',output=?,error=NULL,lease_token=NULL,lease_until=NULL WHERE workflow_id=? AND name=?",
                       (serialized, workflow_id, task))
            db.execute("UPDATE workflows SET revision=revision+1 WHERE id=?", (workflow_id,))
            revision = db.execute("SELECT revision FROM workflows WHERE id=?", (workflow_id,)).fetchone()[0]
            self._event(db, workflow_id, "committed", task,
                        {"revision": revision, "output_sha256": sha256(serialized.encode())})
            return revision

    def fail(self, workflow_id, task, token, error, now=None):
        now = time.time() if now is None else now
        with self.connect(write=True) as db:
            row = self._lease(db, workflow_id, task, token, now)
            status = "failed" if row["attempts"] >= self.max_attempts else "pending"
            db.execute("UPDATE tasks SET status=?,error=?,lease_token=NULL,lease_until=NULL WHERE workflow_id=? AND name=?",
                       (status, str(error), workflow_id, task))
            self._event(db, workflow_id, "failed" if status == "failed" else "retry_scheduled", task,
                        {"attempt": row["attempts"], "error": str(error)})

    def inputs(self, workflow_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM workflows WHERE id=?", (workflow_id,)).fetchone()
            if row is None:
                raise KeyError(workflow_id)
            outputs = {r["name"]: json.loads(r["output"]) for r in db.execute(
                "SELECT name,output FROM tasks WHERE workflow_id=? AND status='done'", (workflow_id,))}
            return row["input_csv"], json.loads(row["config"]), row["input_sha256"], outputs

    def inspect(self, workflow_id):
        with self.connect() as db:
            row = db.execute("SELECT id,input_sha256,revision FROM workflows WHERE id=?", (workflow_id,)).fetchone()
            if row is None:
                raise KeyError(workflow_id)
            tasks = [dict(r) for r in db.execute(
                "SELECT name,status,attempts,error FROM tasks WHERE workflow_id=? ORDER BY position", (workflow_id,))]
            events = [{**dict(r), "detail": json.loads(r["detail"])} for r in db.execute(
                "SELECT id,at,event,task,detail FROM events WHERE workflow_id=? ORDER BY id", (workflow_id,))]
            result = db.execute("SELECT output FROM tasks WHERE workflow_id=? ORDER BY position DESC LIMIT 1", (workflow_id,)).fetchone()[0]
            return {**dict(row), "tasks": tasks, "events": events, "report": json.loads(result) if result else None}


def source_stream(data):
    return io.StringIO(data.decode("utf-8-sig"), newline="")


def independently_verify(data, config, report):
    """Cross-check all numerical outputs with explicit formula implementations."""
    weights, benchmark = config["weights"], config["benchmark"]
    dates, prices = read_prices(source_stream(data), [*weights, benchmark])
    annualization = config["periods_per_year"]
    rf = (1 + config["risk_free_annual"]) ** (1 / annualization) - 1
    raw = {symbol: [(b - a) / a for a, b in zip(series, series[1:])] for symbol, series in prices.items()}
    market = raw[benchmark]
    portfolio = [sum(weights[s] * raw[s][i] for s in weights) for i in range(len(market))]
    checks = {}

    def same(actual, expected):
        return actual is None if expected is None else isinstance(actual, (int, float)) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10)

    def independent_metrics(series):
        n = len(series)
        mu = sum(series) / n
        market_mu = sum(market) / n
        var = sum((x - mu)**2 for x in series) / (n - 1)
        market_var = sum((x - market_mu)**2 for x in market) / (n - 1)
        cov = sum((a - mu) * (b - market_mu) for a, b in zip(series, market)) / (n - 1)
        cumulative, peak, drawdown = 0.0, 0.0, 0.0
        for r in series:
            cumulative += math.log1p(r)
            peak = max(peak, cumulative)
            drawdown = min(drawdown, math.expm1(cumulative - peak))
        return {"observations": n, "cumulative_return": math.expm1(cumulative),
                "annualized_volatility": math.sqrt(var * annualization),
                "annualized_sharpe": (mu - rf) * math.sqrt(annualization / var) if var else None,
                "maximum_drawdown": drawdown, "beta": cov / market_var if market_var else None,
                "benchmark_correlation": cov / math.sqrt(var * market_var) if var and market_var else None}

    candidates = [("portfolio", portfolio, report["portfolio"]), ("benchmark", market, report["benchmark"])]
    candidates += [(f"assets.{symbol}", raw[symbol], report["assets"][symbol]) for symbol in weights]
    for label, sequence, observed in candidates:
        for metric, expected in independent_metrics(sequence).items():
            checks[f"{label}.{metric}"] = same(observed[metric], expected)
    checks["date_range"] = report["date_start"] == dates[0].isoformat() and report["date_end"] == dates[-1].isoformat()
    checks["weights"] = report["weights"] == weights
    checks["benchmark"] = report["benchmark_symbol"] == benchmark
    return {"passed": sum(checks.values()), "total": len(checks), "all_passed": all(checks.values()), "checks": checks}


def execute_stage(task, data, config, digest, outputs):
    if sha256(data) != digest:
        raise RuntimeError("Persisted dataset hash mismatch")
    if config.get("workflow_type", "portfolio") != "portfolio":
        return execute_template_stage(task,data,config,digest,outputs)
    if task == "validate_input":
        dates, _ = read_prices(source_stream(data), [*config["weights"], config["benchmark"]])
        return {"input_sha256": digest, "price_observations": len(dates), "date_start": dates[0].isoformat(), "date_end": dates[-1].isoformat()}
    if task == "calculate_metrics":
        return analyze(source_stream(data), config["weights"], config["benchmark"], config["periods_per_year"], config["risk_free_annual"])
    if task == "verify_metrics":
        result = independently_verify(data, config, outputs["calculate_metrics"])
        if not result["all_passed"]:
            raise ValueError("Independent verification failed")
        return result
    if task in {"draft_findings", "review_findings"}:
        return execute_model_stage(task, config, outputs)
    if task == "assemble_report":
        report = {"input": outputs["validate_input"], "financial_analysis": outputs["calculate_metrics"],
                  "verification": outputs["verify_metrics"], "purpose": "research demonstration; no trade execution"}
        if config.get("model_mode", "none") != "none":
            report["model_review"] = {"mode": config["model_mode"], "draft": outputs["draft_findings"],
                                      "review": outputs["review_findings"], "numerical_calculations": "Python; no model-generated numeric values"}
        return report
    raise ValueError(f"Unknown task: {task}")


def run(store, workflow_id, stop_after=None, executor=execute_stage):
    """Run all outstanding tasks; a worker may safely stop between commits."""
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop_after must be positive")
    completed = 0
    while stop_after is None or completed < stop_after:
        claim = store.claim(workflow_id)
        if claim["status"] != "claimed":
            return {**claim, "newly_completed": completed}
        task, token = claim["task"], claim["token"]
        try:
            output = executor(task, *store.inputs(workflow_id))
            store.commit(workflow_id, task, token, output)
        except LeaseConflict:
            return {"status": "lease_conflict", "newly_completed": completed}
        except Exception as error:
            try:
                store.fail(workflow_id, task, token, error)
            except LeaseConflict:
                return {"status": "lease_conflict", "newly_completed": completed}
            continue
        completed += 1
    status = "complete" if all(t["status"] == "done" for t in store.inspect(workflow_id)["tasks"]) else "paused"
    return {"status": status, "newly_completed": completed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("workflow.sqlite3"))
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("start", help="Create or resume an identical workflow")
    start.add_argument("id")
    start.add_argument("csv", type=Path)
    start.add_argument("--weights", default='{"asset_a":0.6,"asset_b":0.4}')
    start.add_argument("--benchmark", default="benchmark")
    start.add_argument("--models", choices=("none", "mock", "ollama"), default="none",
                       help="Model review mode; default no model calls")
    start.add_argument("--stop-after", type=int)
    market = sub.add_parser("start-market", help="Run the registered market-direction forecast workflow")
    market.add_argument("id")
    market.add_argument("csv",type=Path)
    market.add_argument("--test-start",required=True)
    market.add_argument("--data-kind",choices=("synthetic","authorized-market-data"),default="synthetic")
    market.add_argument("--min-train",type=int,default=504)
    market.add_argument("--refit-every",type=int,default=63)
    market.add_argument("--epochs",type=int,default=180)
    market.add_argument("--stop-after",type=int)
    doc = sub.add_parser("start-document", help="Run a registered non-financial document quality workflow")
    doc.add_argument("id")
    doc.add_argument("file",type=Path)
    doc.add_argument("--required-heading",action="append",required=True)
    doc.add_argument("--stop-after",type=int)
    resume = sub.add_parser("resume", help="Resume from persisted inputs and checkpoints")
    resume.add_argument("id")
    resume.add_argument("--stop-after", type=int)
    inspect = sub.add_parser("inspect", help="Display checkpoints, audit history and completed report")
    inspect.add_argument("id")
    fork = sub.add_parser("fork",help="Restore a prior committed revision into a new local workflow")
    fork.add_argument("source_id")
    fork.add_argument("new_id")
    fork.add_argument("--revision",type=int,required=True)
    export = sub.add_parser("export",help="Export an explicitly shareable portable checkpoint")
    export.add_argument("id")
    export.add_argument("output",type=Path)
    export.add_argument("--revision",type=int)
    export.add_argument("--confirm-shareable",action="store_true",required=True)
    restore = sub.add_parser("import",help="Restore an explicitly supplied portable checkpoint under a new id")
    restore.add_argument("new_id")
    restore.add_argument("checkpoint",type=Path)
    args = parser.parse_args()
    # Each model stage may try two bounded 90-second local calls, plus validation.
    store = Store(args.db, lease_seconds=300)
    if args.command == "start":
        config = {"weights": json.loads(args.weights), "benchmark": args.benchmark,
                  "periods_per_year": 252, "risk_free_annual": 0.0}
        if args.models != "none":
            config["model_mode"] = args.models
            config["data_kind"] = "synthetic"
        store.create(args.id, args.csv.read_bytes(), config)
    if args.command == "start-market":
        config={"workflow_type":"market_forecast","test_start":args.test_start,"data_kind":args.data_kind,
                "min_train":args.min_train,"refit_every":args.refit_every,"epochs":args.epochs}
        store.create(args.id,args.csv.read_bytes(),config)
    if args.command == "start-document":
        config={"workflow_type":"document_quality","required_headings":args.required_heading}
        store.create(args.id,args.file.read_bytes(),config)
    if args.command in {"fork","export","import"}:
        from checkpoints import fork_workflow,export_checkpoint,import_checkpoint
        if args.command == "fork":
            print(json.dumps(fork_workflow(store,args.source_id,args.new_id,args.revision),indent=2))
        elif args.command == "export":
            envelope=export_checkpoint(store,args.id,args.revision,confirm_shareable=args.confirm_shareable)
            with args.output.open("x",encoding="utf-8") as file:
                json.dump(envelope,file,indent=2,allow_nan=False)
                file.write("\n")
            print(f"Checkpoint written: {args.output}")
        else:
            # Only the registered templates are accepted; import does not execute tasks.
            envelope=json.loads(args.checkpoint.read_text(encoding="utf-8-sig"))
            print(json.dumps(import_checkpoint(store,args.new_id,envelope),indent=2))
        return 0
    if args.command in {"start", "start-market", "start-document", "resume"}:
        result = run(store, args.id, args.stop_after)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] in {"complete", "paused"} else 1
    print(json.dumps(store.inspect(args.id), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
