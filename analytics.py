"""Deterministic portfolio analytics for the Chat Bridge finance lab.

The input is a synchronized daily price panel. All financial calculations are
ordinary Python, not model-generated numbers. The portfolio is rebalanced to
its stated weights each period; transaction costs and cash flows are excluded.
"""

import argparse
import csv
import json
import math
import statistics
from contextlib import nullcontext
from datetime import date
from pathlib import Path


def read_prices(path, symbols):
    """Read strictly ordered, positive, finite prices; reject ambiguous data."""
    dates, prices = [], {symbol: [] for symbol in symbols}
    source = nullcontext(path) if hasattr(path, "read") else Path(path).open(newline="", encoding="utf-8-sig")
    with source as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"date", *symbols}.issubset(reader.fieldnames):
            raise ValueError("Missing date or required symbol column")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("Duplicate column names")
        for row in reader:
            if None in row:
                raise ValueError("Unexpected extra CSV fields")
            current = date.fromisoformat(row["date"])
            if dates and current <= dates[-1]:
                raise ValueError("Dates must be unique and strictly ascending")
            dates.append(current)
            for symbol in symbols:
                value = float(row[symbol])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid price for {symbol} on {current}")
                prices[symbol].append(value)
    if len(dates) < 3:
        raise ValueError("At least three price observations are required")
    return dates, prices


def simple_returns(prices):
    return [current / previous - 1 for previous, current in zip(prices, prices[1:])]


def max_drawdown(returns):
    equity = peak = 1.0
    worst = 0.0
    for period_return in returns:
        equity *= 1 + period_return
        peak = max(peak, equity)
        worst = min(worst, equity / peak - 1)
    return worst


def metrics(returns, benchmark, periods_per_year=252, risk_free_annual=0.0):
    if len(returns) != len(benchmark) or len(returns) < 2:
        raise ValueError("At least two paired return observations are required")
    if periods_per_year <= 0 or risk_free_annual <= -1:
        raise ValueError("Invalid annualization or risk-free rate")
    sigma = statistics.stdev(returns)
    benchmark_sigma = statistics.stdev(benchmark)
    mean = statistics.mean(returns)
    rf_per_period = math.expm1(math.log1p(risk_free_annual) / periods_per_year)
    return {
        "observations": len(returns),
        "cumulative_return": math.prod(1 + r for r in returns) - 1,
        "annualized_volatility": sigma * math.sqrt(periods_per_year),
        "annualized_sharpe": (mean - rf_per_period) / sigma * math.sqrt(periods_per_year) if sigma else None,
        "maximum_drawdown": max_drawdown(returns),
        "beta": statistics.covariance(returns, benchmark) / benchmark_sigma**2 if benchmark_sigma else None,
        "benchmark_correlation": statistics.correlation(returns, benchmark) if sigma and benchmark_sigma else None,
    }


def analyze(path, weights, benchmark_symbol, periods_per_year=252, risk_free_annual=0.0):
    if not weights or benchmark_symbol in weights:
        raise ValueError("Provide asset weights and a separate benchmark")
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("This demo accepts only finite, nonnegative weights")
    if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-9):
        raise ValueError("Portfolio weights must sum to one")
    dates, prices = read_prices(path, [*weights, benchmark_symbol])
    returns = {symbol: simple_returns(values) for symbol, values in prices.items()}
    benchmark = returns[benchmark_symbol]
    portfolio = [sum(weight * returns[symbol][i] for symbol, weight in weights.items()) for i in range(len(benchmark))]
    return {
        "schema_version": 1,
        "date_start": dates[0].isoformat(),
        "date_end": dates[-1].isoformat(),
        "weights": weights,
        "benchmark_symbol": benchmark_symbol,
        "methodology": {"return_type": "simple", "allocation": "constant weights rebalanced each period", "periods_per_year": periods_per_year, "risk_free_annual": risk_free_annual, "costs": "excluded", "maximum_drawdown_sign": "negative or zero"},
        "portfolio": metrics(portfolio, benchmark, periods_per_year, risk_free_annual),
        "benchmark": metrics(benchmark, benchmark, periods_per_year, risk_free_annual),
        "assets": {symbol: metrics(returns[symbol], benchmark, periods_per_year, risk_free_annual) for symbol in weights},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--weights", default='{"asset_a":0.6,"asset_b":0.4}', help="JSON object of symbol weights")
    parser.add_argument("--benchmark", default="benchmark")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = json.dumps(analyze(args.csv, json.loads(args.weights), args.benchmark), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
