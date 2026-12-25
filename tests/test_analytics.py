import math
import tempfile
import unittest
from pathlib import Path

from analytics import analyze, max_drawdown, metrics, read_prices, simple_returns


class AnalyticsTests(unittest.TestCase):
    def test_simple_returns(self):
        self.assertAlmostEqual(simple_returns([100, 110, 99])[0], 0.1)
        self.assertAlmostEqual(simple_returns([100, 110, 99])[1], -0.1)

    def test_drawdown(self):
        self.assertAlmostEqual(max_drawdown([0.10, -0.20, 0.10]), -0.20)

    def test_identical_benchmark(self):
        r = [0.02, -0.01, 0.03, -0.02]
        result = metrics(r, r)
        self.assertAlmostEqual(result["beta"], 1.0)
        self.assertAlmostEqual(result["benchmark_correlation"], 1.0)
        self.assertAlmostEqual(result["cumulative_return"], math.prod(1 + x for x in r) - 1)

    def test_constant_returns(self):
        result = metrics([0.01, 0.01], [0.02, 0.02])
        self.assertIsNone(result["annualized_sharpe"])
        self.assertIsNone(result["beta"])
        self.assertIsNone(result["benchmark_correlation"])

    def test_duplicate_dates_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.csv"
            path.write_text("date,x\n2026-01-05,100\n2026-01-05,101\n2026-01-06,102\n")
            with self.assertRaisesRegex(ValueError, "unique"):
                read_prices(path, ["x"])

    def test_fixture_and_weights(self):
        fixture = Path(__file__).resolve().parents[1] / "data" / "synthetic_prices.csv"
        report = analyze(fixture, {"asset_a": 0.6, "asset_b": 0.4}, "benchmark")
        self.assertEqual(report["portfolio"]["observations"], 11)
        self.assertAlmostEqual(report["benchmark"]["cumulative_return"], 0.05)
        self.assertLessEqual(report["portfolio"]["maximum_drawdown"], 0)
        with self.assertRaisesRegex(ValueError, "sum"):
            analyze(fixture, {"asset_a": 0.6}, "benchmark")


if __name__ == "__main__":
    unittest.main()
