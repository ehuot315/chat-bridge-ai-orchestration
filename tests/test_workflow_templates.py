import tempfile
import unittest
from pathlib import Path

from market_fixture import generate
from workflow import Store,run
from workflow_templates import MARKET_STAGES,TEXT_STAGES


class TemplateTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.store=Store(self.root/"templates.sqlite3")

    def test_market_template_checkpoint_resume(self):
        fixture=self.root/"market.csv"
        generate(fixture,180)
        config={"workflow_type":"market_forecast","test_start":"2018-05-01","data_kind":"synthetic",
                "min_train":50,"refit_every":20,"epochs":10}
        self.store.create("market",fixture.read_bytes(),config)
        self.assertEqual(run(self.store,"market",stop_after=2)["status"],"paused")
        # Input snapshot is sufficient even when the source file no longer exists.
        fixture.unlink()
        self.assertEqual(run(Store(self.root/"templates.sqlite3"),"market")["newly_completed"],2)
        state=self.store.inspect("market")
        self.assertEqual([t["name"] for t in state["tasks"]],list(MARKET_STAGES))
        self.assertTrue(state["report"]["methodology_validation"]["all_passed"])
        self.assertEqual(state["report"]["methodology_validation"]["total"],20)
        self.assertEqual(set(state["report"]["benchmark_comparison"]),{"QQQ","SPY"})

    def test_non_financial_document_uses_same_engine(self):
        config={"workflow_type":"document_quality","required_headings":["Overview","Results","Limitations"]}
        self.store.create("text",b"# Overview\nA fictional report.\n# Results\nInitial work.\n",config)
        self.assertEqual(run(self.store,"text"),{"status":"complete","newly_completed":3})
        state=self.store.inspect("text")
        self.assertEqual([t["name"] for t in state["tasks"]],list(TEXT_STAGES))
        self.assertEqual(state["report"]["structure"]["missing_headings"],["Limitations"])
        self.assertEqual(run(self.store,"text")["newly_completed"],0)

    def test_unknown_template_rejected(self):
        with self.assertRaisesRegex(ValueError,"Unknown workflow template"):
            self.store.create("invalid",b"sample",{"workflow_type":"arbitrary-code-execution"})
