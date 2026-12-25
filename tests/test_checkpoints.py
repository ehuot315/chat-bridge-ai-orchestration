import copy
import tempfile
import unittest
from pathlib import Path

from checkpoints import export_checkpoint, fork_workflow, import_checkpoint
from workflow import Store, run


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = Store(self.root / "source.sqlite3")
        self.data = (Path(__file__).resolve().parents[1] / "data" / "synthetic_prices.csv").read_bytes()
        self.config = {"weights": {"asset_a": 0.6, "asset_b": 0.4}, "benchmark": "benchmark",
                       "periods_per_year": 252, "risk_free_annual": 0.0, "data_kind": "synthetic"}
        self.store.create("source", self.data, self.config)
        self.assertEqual(run(self.store, "source")["status"], "complete")

    def test_fork_prior_revision_keeps_original_unchanged(self):
        before = self.store.inspect("source")
        result = fork_workflow(self.store, "source", "branch", 2)
        self.assertEqual(result["pending_tasks"], 2)
        self.assertEqual(run(self.store, "branch"), {"status": "complete", "newly_completed": 2})
        self.assertEqual(self.store.inspect("branch")["report"], before["report"])
        self.assertEqual(self.store.inspect("source"), before)

    def test_portable_transfer_between_databases(self):
        envelope = export_checkpoint(self.store, "source", 2, confirm_shareable=True)
        target = Store(self.root / "target.sqlite3")
        result = import_checkpoint(target, "transferred", envelope)
        self.assertEqual(result["restored_revision"], 2)
        self.assertEqual(run(target, "transferred")["newly_completed"], 2)
        self.assertEqual(target.inspect("transferred")["report"], self.store.inspect("source")["report"])
        self.assertEqual(run(target, "transferred")["newly_completed"], 0)

    def test_invalid_input_or_output_rejected_without_partial_restore(self):
        original = export_checkpoint(self.store, "source", 2, confirm_shareable=True)
        for field in ("input", "output", "order", "schema"):
            with self.subTest(field=field):
                envelope = copy.deepcopy(original)
                if field == "input":
                    envelope["input_base64"] = "YQ=="
                elif field == "output":
                    envelope["completed"][0]["output_json"] = "{}"
                elif field == "order":
                    envelope["completed"].reverse()
                else:
                    envelope["version"] = 999
                with self.assertRaises(ValueError):
                    import_checkpoint(self.store, "bad", envelope)
                with self.assertRaises(KeyError):
                    self.store.inspect("bad")

    def test_explicit_shareable_confirmation_and_private_data_policy(self):
        with self.assertRaisesRegex(ValueError, "confirmation"):
            export_checkpoint(self.store, "source")
        self.store.create("private", self.data, {**self.config, "data_kind": "authorized-market-data"})
        with self.assertRaisesRegex(ValueError, "Private market data"):
            export_checkpoint(self.store, "private", confirm_shareable=True)
        self.assertEqual(fork_workflow(self.store, "private", "local-private", 0)["pending_tasks"], 4)
        envelope = export_checkpoint(self.store, "source", confirm_shareable=True)
        envelope["config"]["data_kind"] = "authorized-market-data"
        with self.assertRaisesRegex(ValueError, "private market data"):
            import_checkpoint(self.store, "bad-private", envelope)

    def test_revision_and_destination_validation(self):
        for rev in (-1, 5, True):
            with self.assertRaises(ValueError):
                fork_workflow(self.store, "source", "bad", rev)
        with self.assertRaisesRegex(ValueError, "Destination workflow already exists"):
            fork_workflow(self.store, "source", "source", 0)
        self.assertEqual(fork_workflow(self.store, "source", "zero", 0)["pending_tasks"], 4)
        self.assertEqual(run(self.store, "zero")["newly_completed"], 4)

    def test_full_checkpoint_restores_without_reexecution(self):
        envelope = export_checkpoint(self.store, "source", confirm_shareable=True)
        target = Store(self.root / "target.sqlite3")
        import_checkpoint(target, "restored", envelope)
        self.assertEqual(run(target, "restored"), {"status": "complete", "newly_completed": 0})
        self.assertEqual(target.inspect("restored")["report"], self.store.inspect("source")["report"])
