
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "src/backtesting")
)

from benchmark_comparison import (
    align_prices,
    build_benchmark_equity,
    build_buy_and_hold,
    calculate_returns,
    calculate_performance,
    calculate_relative_metrics,
)


class TestBenchmarkComparison(unittest.TestCase):

    def setUp(self):

        self.dates = pd.date_range(
            "2026-01-05",
            periods=4,
            freq="B",
        )

        self.calendar = self.dates[1:]

        self.prices = pd.Series(
            [100, 105, 110, 120],
            index=self.dates,
        )

    def test_price_alignment(self):

        aligned, baseline = align_prices(
            self.prices,
            self.calendar,
        )

        self.assertEqual(baseline, 100)
        self.assertEqual(len(aligned), 3)

    def test_missing_baseline(self):

        with self.assertRaises(ValueError):

            align_prices(
                self.prices.iloc[1:],
                self.calendar,
            )

    
    def test_missing_price(self):

        aligned, baseline = align_prices(
            self.prices.drop(self.dates[2]),
            self.calendar,
        )

        self.assertAlmostEqual(
            aligned.loc[self.dates[2]],
            105.0,
        )

        self.assertEqual(baseline, 100)


    def test_multiple_missing_prices(self):

        prices = self.prices.drop(
            [self.dates[1], self.dates[2]]
        )

        with self.assertRaises(ValueError):

            align_prices(
                prices,
                self.calendar,
            )


    def test_benchmark_equity(self):

        result = build_benchmark_equity(
            self.prices,
            self.calendar,
            100000,
        )

        self.assertAlmostEqual(
            result.iloc[-1],
            120000,
        )

    def test_buy_and_hold(self):

        prices = {
            "A.NS": self.prices,
            "B.NS": pd.Series(
                [100, 100, 100, 100],
                index=self.dates,
            ),
        }

        result = build_buy_and_hold(
            prices,
            self.calendar,
            100000,
        )

        self.assertAlmostEqual(
            result.iloc[-1],
            110000,
        )

    def test_daily_returns(self):

        result = calculate_returns(
            [1050, 1100, 1200],
            1000,
        )

        self.assertAlmostEqual(
            result[0],
            0.05,
        )

        self.assertAlmostEqual(
            np.prod(1 + result) - 1,
            0.20,
        )

    def test_performance(self):

        result = calculate_performance(
            [1000, 1200, 1080],
            1000,
        )

        self.assertAlmostEqual(
            result["total_return_pct"],
            8.0,
        )

        self.assertAlmostEqual(
            result["maximum_drawdown_pct"],
            10.0,
        )

    def test_identical_returns(self):

        returns = [
            0.01, -0.01, 0.02, 0.005
        ]

        result = calculate_relative_metrics(
            returns,
            returns,
        )

        self.assertAlmostEqual(
            result["beta"], 1.0
        )

        self.assertAlmostEqual(
            result["annualized_alpha_pct"],
            0.0,
        )

        self.assertAlmostEqual(
            result["correlation"], 1.0
        )

        self.assertAlmostEqual(
            result["tracking_error_pct"],
            0.0,
        )

        self.assertIsNone(
            result["information_ratio"]
        )

    def test_beta(self):

        benchmark = np.array([
            0.01, -0.02, 0.03, -0.01
        ])

        strategy = benchmark * 2

        result = calculate_relative_metrics(
            strategy,
            benchmark,
        )

        self.assertAlmostEqual(
            result["beta"], 2.0
        )

    def test_constant_benchmark(self):

        result = calculate_relative_metrics(
            [0.01, -0.01, 0.02],
            [0.01, 0.01, 0.01],
        )

        self.assertIsNone(result["beta"])

        self.assertIsNone(
            result["correlation"]
        )

    def test_mismatched_returns(self):

        with self.assertRaises(ValueError):

            calculate_relative_metrics(
                [0.01, 0.02],
                [0.01],
            )


if __name__ == "__main__":
    unittest.main()
