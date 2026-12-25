import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from model_routing import (InvalidReview, MockProvider, OllamaProvider, ProviderError, Reply,
                           Router, RoutingError, evidence, make_router, validate_review)
from workflow import Store, run


FIXTURE = (Path(__file__).resolve().parents[1] / "data" / "synthetic_prices.csv").read_bytes()
CONFIG = {"weights": {"asset_a": 0.6, "asset_b": 0.4}, "benchmark": "benchmark",
          "periods_per_year": 252, "risk_free_annual": 0.0, "model_mode": "mock", "data_kind": "synthetic"}
EVIDENCE = evidence({"portfolio": {"observations": 11, "cumulative_return": 0.05, "annualized_volatility": 0.25,
                                   "maximum_drawdown": -0.03, "annualized_sharpe": 2, "beta": 0.8},
                     "benchmark": {"observations": 11, "cumulative_return": 0.04, "annualized_volatility": 0.30,
                                   "maximum_drawdown": -0.02, "annualized_sharpe": 1.8, "beta": 1}}, "synthetic")


class Stub:
    kind = "mock-test"

    def __init__(self, name, result):
        self.name, self.result = name, result

    def generate(self, task, payload):
        if isinstance(self.result, Exception):
            raise self.result
        return Reply(self.result)


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.valid = MockProvider("example").generate("draft_findings", EVIDENCE).value

    def test_unavailable_primary_falls_back(self):
        router = Router([Stub("primary", ProviderError("simulated outage")), Stub("backup", self.valid)])
        result = router.route("draft_findings", EVIDENCE)
        self.assertEqual(result["provider"], "backup")
        self.assertEqual([x["status"] for x in result["attempts"]], ["unavailable", "accepted"])

    def test_wrong_financial_direction_is_rejected_and_fallback_runs(self):
        invalid = copy.deepcopy(self.valid)
        invalid["findings"][0]["direction"] = "lower"
        result = Router([Stub("primary", invalid), Stub("backup", self.valid)]).route("draft_findings", EVIDENCE)
        self.assertEqual(result["provider"], "backup")
        self.assertEqual(result["attempts"][0]["status"], "rejected")

    def test_omitted_limitation_is_rejected(self):
        invalid = copy.deepcopy(self.valid)
        invalid["limitations"].remove("synthetic_data")
        with self.assertRaises(InvalidReview):
            validate_review(invalid, EVIDENCE, "draft_findings")

    def test_duplicate_findings_rejected(self):
        invalid = copy.deepcopy(self.valid)
        invalid["findings"][1] = invalid["findings"][0]
        with self.assertRaises(InvalidReview):
            validate_review(invalid, EVIDENCE, "draft_findings")

    def test_reviewer_prefers_different_provider_and_same_metrics(self):
        router = make_router("mock")
        draft = router.route("draft_findings", EVIDENCE)
        review_payload = {**EVIDENCE, "draft_findings": [{"metric": f["metric"]} for f in draft["output"]["findings"]]}
        review = router.route("review_findings", review_payload, avoid=draft["provider"])
        self.assertTrue(review["different_from_draft"])
        self.assertEqual(draft["output"], review["output"])

    def test_all_fail_explicitly(self):
        with self.assertRaises(RoutingError) as ctx:
            Router([Stub("first", ProviderError("offline")), Stub("second", None)]).route("draft_findings", EVIDENCE)
        self.assertEqual(len(ctx.exception.attempts), 2)

    def test_live_route_never_uses_mock(self):
        self.assertEqual({p.kind for p in make_router("ollama").providers}, {"ollama-local"})
        with self.assertRaises(ValueError):
            OllamaProvider("remote-model:cloud")

    def test_ollama_request_is_loopback_and_structured(self):
        fake = MagicMock()
        fake.open.return_value.__enter__.return_value.read.return_value = json.dumps(
            {"done": True, "response": json.dumps(self.valid), "prompt_eval_count": 150, "eval_count": 40}).encode()
        with patch("urllib.request.build_opener", return_value=fake):
            reply = OllamaProvider("qwen2.5:3b").generate("draft_findings", EVIDENCE)
        request = fake.open.call_args.args[0]
        body = json.loads(request.data)
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/generate")
        self.assertFalse(body["stream"])
        self.assertEqual(body["format"]["type"], "object")
        self.assertEqual(reply.prompt_tokens, 150)
        self.assertEqual(reply.completion_tokens, 40)

    def test_full_mock_workflow_runs_six_stages_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory) / "test.sqlite3")
            store.create("models", FIXTURE, CONFIG)
            self.assertEqual(run(store, "models"), {"status": "complete", "newly_completed": 6})
            state = store.inspect("models")
            model = state["report"]["model_review"]
            self.assertEqual(model["mode"], "mock")
            self.assertEqual(model["draft"]["kind"], "mock")
            self.assertTrue(model["review"]["different_from_draft"])
            self.assertTrue(state["report"]["verification"]["all_passed"])
            self.assertEqual(run(store, "models")["newly_completed"], 0)
            self.assertEqual(store.inspect("models"), state)


if __name__ == "__main__":
    unittest.main()
