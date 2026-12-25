import tempfile
import unittest
from datetime import date
from pathlib import Path

from analytics import read_prices
from market_fixture import generate
from market_research import LogisticRegression, make_observations, research, scores, walk_forward


class MarketResearchTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/"fictional.csv"
        generate(self.path,180)
        self.dates,self.prices=read_prices(self.path,["QQQ","SPY"])
        self.rows=make_observations(self.dates,self.prices["QQQ"],self.prices["SPY"])

    def test_future_price_cannot_change_earlier_features(self):
        cutoff=50
        altered=list(self.prices["QQQ"])
        for i in range(cutoff+1,len(altered)):
            altered[i]*=2
        changed=make_observations(self.dates,altered,self.prices["SPY"])
        for a,b in zip(self.rows,changed):
            if a.signal_date<=self.dates[cutoff]:
                self.assertEqual(a.features,b.features)

    def test_labels_reference_exact_next_close(self):
        first=self.rows[0]
        self.assertEqual(first.signal_date,self.dates[20])
        self.assertEqual(first.outcome_date,self.dates[21])
        self.assertEqual(first.label,int(self.prices["QQQ"][21]>self.prices["QQQ"][20]))

    def test_training_scaler_not_influenced_by_future_rows(self):
        train=self.rows[:40]
        model=LogisticRegression(epochs=20).fit(train)
        prediction=model.predict_probability(self.rows[40].features)
        self.assertTrue(0<prediction<1)
        for center,column in zip(model.center,zip(*(r.features for r in train))):
            self.assertAlmostEqual(center,sum(column)/len(column))

    def test_walk_forward_dates_and_baseline_correctness(self):
        result=walk_forward(self.rows,self.dates[100],min_train=50,refit_every=20,epochs=15)
        self.assertGreater(result["logistic_model"]["observations"],0)
        self.assertEqual(result["logistic_model"]["observations"],result["historical_positive_rate_baseline"]["observations"])
        self.assertEqual(result["always_up_accuracy"],result["logistic_model"]["actual_positive_fraction"])
        for fold in result["refits"]:
            self.assertLessEqual(fold["latest_training_outcome"],fold["first_signal_date"])

    def test_brier_score_known_example(self):
        r=scores([1,0],[0.8,0.25])
        self.assertAlmostEqual(r["brier_score"],(0.04+0.0625)/2)
        self.assertEqual(r["accuracy"],1)

    def test_two_proxy_report_and_reproducibility(self):
        a=research(self.path,self.dates[100],min_train=50,refit_every=20,epochs=15)
        b=research(self.path,self.dates[100],min_train=50,refit_every=20,epochs=15)
        self.assertEqual(a,b)
        self.assertEqual(set(a["results"]),{"QQQ","SPY"})
        self.assertEqual(a["data_kind"],"synthetic")

    def test_unavailable_holdout_rejected(self):
        with self.assertRaises(ValueError):
            walk_forward(self.rows,date(2050,1,1),min_train=50,epochs=5)
