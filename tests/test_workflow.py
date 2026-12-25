import copy
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from workflow import LeaseConflict, STAGES, Store, execute_stage, independently_verify, run


FIXTURE = (Path(__file__).resolve().parents[1] / "data" / "synthetic_prices.csv").read_bytes()
CONFIG = {"weights": {"asset_a": 0.6, "asset_b": 0.4}, "benchmark": "benchmark",
          "periods_per_year": 252, "risk_free_annual": 0.0}


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / "test.sqlite3"
        self.store = Store(self.database, lease_seconds=10)
        self.store.create("research", FIXTURE, CONFIG)

    def test_one_command_finishes_and_rerun_is_noop(self):
        self.assertEqual(run(self.store, "research"), {"status": "complete", "newly_completed": 4})
        first = self.store.inspect("research")
        self.assertEqual(first["revision"], 4)
        self.assertTrue(first["report"]["verification"]["all_passed"])
        self.assertEqual(first["report"]["verification"]["total"], 31)
        self.assertEqual(run(self.store, "research"), {"status": "complete", "newly_completed": 0})
        self.assertEqual(first, self.store.inspect("research"))

    def test_restart_preserves_completed_tasks(self):
        self.assertEqual(run(self.store, "research", stop_after=2)["status"], "paused")
        reopened = Store(self.database)
        state = reopened.inspect("research")
        self.assertEqual(state["revision"], 2)
        self.assertEqual(run(reopened, "research"), {"status": "complete", "newly_completed": 2})
        self.assertEqual([t["attempts"] for t in reopened.inspect("research")["tasks"]], [1, 1, 1, 1])

    def test_identical_id_is_idempotent_and_conflicts_rejected(self):
        self.assertFalse(self.store.create("research", FIXTURE, CONFIG))
        with self.assertRaisesRegex(ValueError, "different input"):
            self.store.create("research", FIXTURE + b"\n", CONFIG)
        changed = copy.deepcopy(CONFIG)
        changed["weights"] = {"asset_a": 0.5, "asset_b": 0.5}
        with self.assertRaises(ValueError):
            self.store.create("research", FIXTURE, changed)

    def test_same_task_concurrent_claim_has_one_winner(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            claims = list(pool.map(lambda _: self.store.claim("research"), range(8)))
        self.assertEqual(sum(c["status"] == "claimed" for c in claims), 1)
        self.assertEqual(sum(c["status"] == "busy" for c in claims), 7)

    def test_expired_lease_can_recover_and_stale_commit_rejected(self):
        first = self.store.claim("research", now=100)
        self.assertEqual(self.store.claim("research", now=109)["status"], "busy")
        second = self.store.claim("research", now=111)
        self.assertEqual(second["attempt"], 2)
        self.assertEqual(second["task"], first["task"])
        with self.assertRaises(LeaseConflict):
            self.store.commit("research", first["task"], first["token"], {"invalid": True}, now=112)
        self.store.commit("research", second["task"], second["token"], {"verified": True}, now=112)
        with self.assertRaises(LeaseConflict):
            self.store.commit("research", second["task"], second["token"], {"duplicate": True}, now=113)
        self.assertEqual(self.store.inspect("research")["revision"], 1)

    def test_temporary_failure_retried_automatically(self):
        failed_once = False

        def flaky(task, *args):
            nonlocal failed_once
            if task == "calculate_metrics" and not failed_once:
                failed_once = True
                raise RuntimeError("simulated temporary failure")
            return execute_stage(task, *args)

        self.assertEqual(run(self.store, "research", executor=flaky)["status"], "complete")
        status = self.store.inspect("research")
        self.assertEqual([t["attempts"] for t in status["tasks"]], [1, 2, 1, 1])
        self.assertEqual(sum(e["event"] == "retry_scheduled" for e in status["events"]), 1)

    def test_persistent_failure_blocks_downstream(self):
        def fail(*args):
            raise RuntimeError("persistent failure")

        self.assertEqual(run(self.store, "research", executor=fail)["status"], "failed")
        state = self.store.inspect("research")
        self.assertEqual([t["status"] for t in state["tasks"]], ["failed", "pending", "pending", "pending"])
        self.assertEqual(state["tasks"][0]["attempts"], 3)
        self.assertEqual(state["revision"], 0)

    def test_independent_workflows_are_isolated(self):
        self.store.create("second", FIXTURE, CONFIG)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda x: run(self.store, x), ["research", "second"]))
        self.assertTrue(all(r["status"] == "complete" for r in results))
        a, b = self.store.inspect("research"), self.store.inspect("second")
        self.assertEqual(a["report"], b["report"])
        self.assertEqual(a["revision"], b["revision"])
        self.assertEqual([t["name"] for t in a["tasks"]], list(STAGES))

    def test_tampered_metrics_detected(self):
        run(self.store, "research")
        report = self.store.inspect("research")["report"]["financial_analysis"]
        report["portfolio"]["cumulative_return"] += 0.01
        result = independently_verify(FIXTURE, CONFIG, report)
        self.assertFalse(result["all_passed"])
        self.assertFalse(result["checks"]["portfolio.cumulative_return"])


if __name__ == "__main__":
    unittest.main()
