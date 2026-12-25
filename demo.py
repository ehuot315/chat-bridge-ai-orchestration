"""One-command, offline demonstration using synthetic data and mock model adapters."""

import json
import tempfile
from pathlib import Path

from checkpoints import export_checkpoint, fork_workflow, import_checkpoint
from market_fixture import generate
from workflow import Store, run


def demonstrate():
    data = (Path(__file__).resolve().parent / "data" / "synthetic_prices.csv").read_bytes()
    config = {"weights": {"asset_a": 0.6, "asset_b": 0.4}, "benchmark": "benchmark",
              "periods_per_year": 252, "risk_free_annual": 0.0}
    with tempfile.TemporaryDirectory(prefix="chat-bridge-demo-") as directory:
        root = Path(directory)
        source = Store(root / "source.sqlite3")
        target = Store(root / "target.sqlite3")
        source.create("portfolio", data, config)
        paused = run(source, "portfolio", stop_after=2)
        checkpoint = export_checkpoint(source, "portfolio", confirm_shareable=True)
        imported = import_checkpoint(target, "restored", json.loads(json.dumps(checkpoint)))
        resumed = run(target, "restored")
        rerun = run(target, "restored")
        fork_workflow(source, "portfolio", "earlier", 1)
        forked = run(source, "earlier")
        report = target.inspect("restored")["report"]
        assert report == source.inspect("earlier")["report"]
        assert source.inspect("portfolio")["revision"] == 2
        assert paused == {"status": "paused", "newly_completed": 2}
        assert resumed == {"status": "complete", "newly_completed": 2}
        assert rerun == {"status": "complete", "newly_completed": 0}
        assert forked == {"status": "complete", "newly_completed": 3}
        assert report["verification"]["all_passed"]

        source.create("model-review", data, {**config, "model_mode": "mock", "data_kind": "synthetic"})
        models = run(source, "model-review")
        model_report = source.inspect("model-review")["report"]["model_review"]
        assert models == {"status": "complete", "newly_completed": 6}
        assert model_report["mode"] == "mock" and model_report["review"]["different_from_draft"]

        fixture = root / "market.csv"
        generate(fixture, 180)
        source.create("market", fixture.read_bytes(), {"workflow_type": "market_forecast", "test_start": "2018-05-01",
                      "data_kind": "synthetic", "min_train": 50, "refit_every": 20, "epochs": 10})
        assert run(source, "market")["status"] == "complete"
        market = source.inspect("market")["report"]["methodology_validation"]
        assert market["all_passed"]

        source.create("document", b"# Overview\nFictional report.\n# Results\nExample.\n",
                      {"workflow_type": "document_quality", "required_headings": ["Overview", "Results", "Limitations"]})
        assert run(source, "document")["status"] == "complete"
        missing = source.inspect("document")["report"]["structure"]["missing_headings"]
        assert missing == ["Limitations"]

        return {"status": "passed", "mode": "offline synthetic; simulated model adapters",
                "checkpoint_revision": imported["restored_revision"], "resumed_stages": resumed["newly_completed"],
                "duplicate_stages_on_rerun": rerun["newly_completed"], "fork_report_matches": True,
                "original_revision_preserved": True,
                "portfolio_checks": {"passed": report["verification"]["passed"], "total": report["verification"]["total"]},
                "mock_model_stages": models["newly_completed"],
                "market_methodology_checks": {"passed": market["passed"], "total": market["total"]},
                "document_missing_headings": missing}


if __name__ == "__main__":
    print(json.dumps(demonstrate(), indent=2))
