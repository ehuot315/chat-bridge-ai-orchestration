"""Educational walk-forward equity-proxy direction forecasting experiment.

QQQ and SPY can represent Nasdaq-100 and S&P 500 exposure, respectively, but
are not NQ/ES futures contracts. This evaluates historical next-session
classification only; it does not place trades or generate a live recommendation.
"""

import argparse
import hashlib
import io
import json
import math
import statistics
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from analytics import read_prices


FEATURES = ("target_1d_log_return", "target_5d_log_return", "target_20d_log_return",
            "target_20d_realized_volatility", "other_1d_log_return", "other_5d_log_return",
            "target_minus_other_5d_log_return")


@dataclass(frozen=True)
class Observation:
    signal_date: date
    outcome_date: date
    features: tuple
    label: int


def make_observations(dates, target, other):
    if len(dates) != len(target) or len(target) != len(other):
        raise ValueError("Input panels must share aligned dates")
    if not all(math.isfinite(p) and p > 0 for p in [*target, *other]):
        raise ValueError("Prices must be positive and finite")
    if any(b <= a for a, b in zip(dates, dates[1:])):
        raise ValueError("Dates must be sorted and unique")
    target_daily = [math.log(b/a) for a, b in zip(target, target[1:])]
    other_daily = [math.log(b/a) for a, b in zip(other, other[1:])]
    rows = []
    for i in range(20, len(dates)-1):
        target_5 = math.log(target[i]/target[i-5])
        other_5 = math.log(other[i]/other[i-5])
        x = (target_daily[i-1], target_5, math.log(target[i]/target[i-20]),
             statistics.stdev(target_daily[i-20:i])*math.sqrt(252),
             other_daily[i-1], other_5, target_5-other_5)
        # Only the label uses the subsequent close. Features end on signal_date.
        rows.append(Observation(dates[i], dates[i+1], x, int(target[i+1] > target[i])))
    return rows


def sigmoid(x):
    if x >= 0:
        return 1/(1+math.exp(-x))
    e = math.exp(x)
    return e/(1+e)


class LogisticRegression:
    """Small, transparent L2-regularized batch-gradient implementation."""
    def __init__(self, epochs=180, learning_rate=0.08, l2=0.02):
        self.epochs, self.learning_rate, self.l2 = epochs, learning_rate, l2

    def fit(self, rows):
        if not rows or self.epochs < 1 or self.learning_rate <= 0 or self.l2 < 0:
            raise ValueError("Invalid training configuration")
        width = len(rows[0].features)
        columns = list(zip(*(row.features for row in rows)))
        self.center = [statistics.mean(col) for col in columns]
        self.scale = [statistics.pstdev(col) or 1 for col in columns]
        matrix = [self.transform(row.features) for row in rows]
        self.coefficients = [0.0]*width
        self.intercept = 0.0
        n = len(rows)
        for _ in range(self.epochs):
            gradients, intercept_grad = [0.0]*width, 0.0
            for x, row in zip(matrix, rows):
                error = sigmoid(self.intercept+sum(w*v for w,v in zip(self.coefficients,x)))-row.label
                intercept_grad += error
                for j, value in enumerate(x):
                    gradients[j] += error*value
            self.intercept -= self.learning_rate*intercept_grad/n
            self.coefficients = [w-self.learning_rate*(g/n+self.l2*w) for w,g in zip(self.coefficients,gradients)]
        return self

    def transform(self, features):
        return [(x-m)/s for x,m,s in zip(features,self.center,self.scale)]

    def predict_probability(self, features):
        return sigmoid(self.intercept+sum(w*x for w,x in zip(self.coefficients,self.transform(features))))


def scores(y, probabilities):
    if not y or len(y) != len(probabilities) or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
        raise ValueError("Invalid probability inputs")
    decisions = [int(p >= 0.5) for p in probabilities]
    positives, negatives = sum(y), len(y)-sum(y)
    sensitivity = sum(a == b == 1 for a,b in zip(y,decisions))/positives if positives else None
    specificity = sum(a == b == 0 for a,b in zip(y,decisions))/negatives if negatives else None
    clipped = [min(max(p,1e-12),1-1e-12) for p in probabilities]
    return {"observations": len(y), "accuracy": sum(a==b for a,b in zip(y,decisions))/len(y),
            "balanced_accuracy": (sensitivity+specificity)/2 if sensitivity is not None and specificity is not None else None,
            "brier_score": statistics.mean((p-a)**2 for a,p in zip(y,probabilities)),
            "log_loss": -statistics.mean(a*math.log(p)+(1-a)*math.log1p(-p) for a,p in zip(y,clipped)),
            "actual_positive_fraction": positives/len(y)}


def walk_forward(rows, test_start, min_train=504, refit_every=63, epochs=180):
    """Expanding training window; refit and scale only with known outcomes."""
    if min_train < 2 or refit_every < 1:
        raise ValueError("Insufficient training minimum or refit frequency")
    start = next((i for i,row in enumerate(rows) if i>=min_train and row.signal_date>=test_start),None)
    if start is None:
        raise ValueError("Not enough historical data before/after the requested test start")
    if any(row.signal_date >= row.outcome_date for row in rows) or any(a.outcome_date>b.signal_date for a,b in zip(rows,rows[1:])):
        raise ValueError("Observation dates overlap or are out of sequence")
    labels, predictions, baseline, folds = [], [], [], []
    for i in range(start,len(rows)):
        if (i-start)%refit_every==0:
            train = rows[:i]
            # A preceding session's known outcome is available at the current close.
            if train[-1].outcome_date > rows[i].signal_date:
                raise ValueError("Lookahead violation in training outcomes")
            model = LogisticRegression(epochs=epochs).fit(train)
            positive_rate = statistics.mean(r.label for r in train)
            folds.append({"first_signal_date":rows[i].signal_date.isoformat(),"training_observations":len(train),
                          "latest_training_outcome":train[-1].outcome_date.isoformat()})
        predictions.append(model.predict_probability(rows[i].features))
        baseline.append(positive_rate)
        labels.append(rows[i].label)
    return {"first_out_of_sample_signal_date":rows[start].signal_date.isoformat(),
            "last_outcome_date":rows[-1].outcome_date.isoformat(),"refits":folds,
            "logistic_model":scores(labels,predictions),"historical_positive_rate_baseline":scores(labels,baseline),
            "always_up_accuracy":sum(labels)/len(labels), "constant_half_probability_baseline":scores(labels,[0.5]*len(labels)),
            "last_refit_coefficients_standardized":dict(zip(FEATURES,model.coefficients))}


def research_bytes(raw, test_start, min_train=504, refit_every=63, epochs=180, data_kind="synthetic", symbols=("QQQ","SPY")):
    dates, prices = read_prices(io.StringIO(raw.decode("utf-8-sig"),newline=""), symbols)
    results = {}
    for target, other in (symbols,symbols[::-1]):
        rows = make_observations(dates,prices[target],prices[other])
        results[target] = walk_forward(rows,test_start,min_train,refit_every,epochs)
    return {"data_kind":data_kind,"source_sha256":hashlib.sha256(raw).hexdigest(),
            "first_price_date":dates[0].isoformat(),"last_price_date":dates[-1].isoformat(),
            "price_observations":len(dates),"features":list(FEATURES),
            "target":"next observed session close higher than the signal-day close; ties counted as nonpositive",
            "methodology":{"test_start_requested":test_start.isoformat(),"minimum_training_observations":min_train,
                           "refit_every_observations":refit_every,"epochs":epochs,"learning_rate":0.08,"l2":0.02,
                           "standardization":"fit on training data only","split":"expanding chronological walk-forward"},
            "results":results,"limitations":["Historical classification only; not a trading strategy or a live forecast.",
               "QQQ and SPY are ETF proxies, not futures contracts; no leverage, contract rolls, intraday or overnight execution modeled.",
               "No transaction costs, spreads or slippage evaluated.","Historical performance is not evidence of future profitability."]}


def research(path, test_start, min_train=504, refit_every=63, epochs=180, data_kind="synthetic", symbols=("QQQ","SPY")):
    return research_bytes(Path(path).read_bytes(),test_start,min_train,refit_every,epochs,data_kind,symbols)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    p.add_argument("--test-start",type=date.fromisoformat,required=True)
    p.add_argument("--data-kind",choices=("synthetic","authorized-market-data"),default="synthetic")
    p.add_argument("--min-train",type=int,default=504)
    p.add_argument("--refit-every",type=int,default=63)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=research(a.csv,a.test_start,a.min_train,a.refit_every,data_kind=a.data_kind)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for sym,value in result["results"].items():
        print(f"{sym}: evaluations={value['logistic_model']['observations']}, logistic accuracy={value['logistic_model']['accuracy']:.2%}, always-up accuracy={value['always_up_accuracy']:.2%}, model Brier={value['logistic_model']['brier_score']:.4f}, historical-rate Brier={value['historical_positive_rate_baseline']['brier_score']:.4f}")
    print(f"Full result: {a.output}")


if __name__ == "__main__":
    main()
