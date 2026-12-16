
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src/backtesting"))

from risk_metrics import (
    calculate_drawdown,
    calculate_cagr,
    calculate_sharpe,
    calculate_sortino,
    calculate_var_cvar,
    calculate_trade_metrics,
    calculate_risk_metrics,
)


class TestRiskMetrics(unittest.TestCase):

    def test_maximum_drawdown(self):
        result = calculate_drawdown(
            [100, 120, 108, 115], 100
        )
        self.assertAlmostEqual(
            result["Drawdown"].min(), -0.10
        )

    def test_initial_capital_drawdown(self):
        result = calculate_drawdown(
            [90, 95, 100], 100
        )
        self.assertAlmostEqual(
            result["Drawdown"].min(), -0.10
        )

    def test_cagr(self):
        result = calculate_cagr(
            100000, 110000, 252
        )
        self.assertAlmostEqual(result, 0.10)

    def test_sharpe(self):
        result = calculate_sharpe(
            [0.01, -0.005, 0.02, 0.003]
        )
        self.assertTrue(np.isfinite(result))

    def test_zero_volatility(self):
        result = calculate_sharpe([0.01] * 20)
        self.assertIsNone(result)

    def test_sortino(self):
        result = calculate_sortino(
            [0.01, -0.01, 0.02, -0.005]
        )
        self.assertTrue(np.isfinite(result))

    def test_var_cvar(self):
        returns = np.linspace(-0.05, 0.05, 100)
        var, cvar = calculate_var_cvar(returns)
        self.assertGreaterEqual(cvar, var)

    def test_insufficient_var_data(self):
        result = calculate_var_cvar(
            [0.01, -0.01]
        )
        self.assertEqual(result, (None, None))

    def test_profit_factor(self):
        trades = pd.DataFrame({
            "Profit_Loss": [1000, -500, 500, -250]
        })

        result = calculate_trade_metrics(trades)

        self.assertAlmostEqual(
            result["profit_factor"], 2.0
        )

        self.assertAlmostEqual(
            result["win_rate_pct"], 50.0
        )

    def test_no_losing_trades(self):
        trades = pd.DataFrame({
            "Profit_Loss": [100, 200]
        })

        result = calculate_trade_metrics(trades)

        self.assertIsNone(result["profit_factor"])

    def test_complete_risk_report(self):
        equity = np.array([1000, 1100, 1050, 1200])

        previous = np.r_[1000, equity[:-1]]

        portfolio = pd.DataFrame({
            "Date": pd.date_range(
                "2026-01-01", periods=4
            ),
            "Equity": equity,
            "Daily_Return": equity / previous - 1,
        })

        trades = pd.DataFrame({
            "Profit_Loss": [250, -50]
        })

        daily, report = calculate_risk_metrics(
            portfolio, trades, 1000
        )

        self.assertAlmostEqual(
            report["total_return_pct"], 20.0
        )

        self.assertAlmostEqual(
            report["maximum_drawdown_pct"],
            50 / 1100 * 100,
        )

        self.assertEqual(len(daily), 4)


if __name__ == "__main__":
    unittest.main()
