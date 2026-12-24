
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "src/backtesting")
)

from performance_report import (
    safe_number,
    format_number,
    assess_strategy,
    validate_reports,
    build_report,
)


class TestPerformanceReport(unittest.TestCase):

    def setUp(self):

        self.risk = {

            "initial_capital": 100000,

            "final_equity": 110000,

            "total_return_pct": 10,

            "sharpe_ratio": 1.5,

            "maximum_drawdown_pct": 10,

            "profit_factor": 1.8,
        }

        self.benchmark = {

            "strategy_vs_nifty": {

                "total_excess_return_pct_points": 4
            },

            "strategy_vs_buy_and_hold": {

                "total_excess_return_pct_points": 2
            },
        }

        self.reports = {

            "portfolio": {
                "initial_capital": 100000
            },

            "risk": self.risk,

            "benchmark": self.benchmark,

            "transaction_costs": {},
        }

        self.comparison = pd.DataFrame({

            "Strategy": [
                "ML Strategy",
                "NIFTY 50",
                "Buy and Hold",
            ],

            "initial_capital": [
                100000, 100000, 100000
            ],

            "final_equity": [
                110000, 106000, 108000
            ],

            "total_return_pct": [
                10, 6, 8
            ],
        })

    def test_safe_number(self):

        self.assertEqual(
            safe_number("10.5"), 10.5
        )

    def test_invalid_number(self):

        self.assertIsNone(
            safe_number("invalid")
        )

    def test_infinite_number(self):

        self.assertIsNone(
            safe_number(float("inf"))
        )

    def test_missing_number(self):

        self.assertIsNone(
            safe_number(None)
        )

    def test_format_number(self):

        self.assertEqual(
            format_number(10, "%"),
            "10.00%",
        )

    def test_format_missing_number(self):

        self.assertEqual(
            format_number(None),
            "N/A",
        )

    def test_strong_assessment(self):

        result = assess_strategy(
            self.risk,
            self.benchmark,
        )

        self.assertEqual(
            result["passed_checks"], 6
        )

        self.assertEqual(
            result["score_pct"], 100
        )

        self.assertFalse(
            result["live_trading_approved"]
        )

    def test_weak_assessment(self):

        risk = {

            "total_return_pct": -10,

            "sharpe_ratio": -1,

            "maximum_drawdown_pct": 30,

            "profit_factor": 0.5,
        }

        benchmark = {

            "strategy_vs_nifty": {
                "total_excess_return_pct_points": -5
            },

            "strategy_vs_buy_and_hold": {
                "total_excess_return_pct_points": -3
            },
        }

        result = assess_strategy(
            risk, benchmark
        )

        self.assertEqual(
            result["passed_checks"], 0
        )

        self.assertEqual(
            result["assessment"],
            "WEAK_HISTORICAL_RESULTS",
        )

    def test_missing_metrics(self):

        result = assess_strategy({}, {})

        self.assertEqual(
            result["unavailable_checks"], 6
        )

        self.assertEqual(
            result["assessment"],
            "INSUFFICIENT_METRICS",
        )

    def test_report_validation(self):

        validate_reports(
            self.reports,
            self.comparison,
        )

    def test_inconsistent_report(self):

        self.comparison.loc[
            0, "final_equity"
        ] = 120000

        with self.assertRaises(ValueError):

            validate_reports(
                self.reports,
                self.comparison,
            )

    def test_build_report(self):

        result = build_report(
            self.reports,
            self.comparison,
        )

        self.assertEqual(
            result["performance"][
                "total_return_pct"
            ],
            10,
        )

        self.assertIn(
            "risk_metrics", result
        )

        self.assertIn(
            "strategy_assessment", result
        )

        self.assertIn(
            "limitations", result
        )


if __name__ == "__main__":
    unittest.main()
