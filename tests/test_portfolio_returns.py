
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src/backtesting"),
)

from portfolio_returns import (
    calculate_stock_equity,
    build_portfolio,
    validate_portfolio,
)


class TestPortfolioReturns(unittest.TestCase):

    def setUp(self):

        self.dates = pd.date_range(
            "2026-01-05",
            periods=4,
            freq="B",
        )

        self.market = pd.DataFrame({

            "Date": self.dates,

            "Ticker": ["TEST.NS"] * 4,

            "Close": [100, 105, 110, 108],
        })

        self.trades = pd.DataFrame([{

            "Ticker": "TEST.NS",

            "Entry_Date": self.dates[1],

            "Exit_Date": self.dates[3],

            "Quantity": 5,

            "Invested_Amount": 502.0,

            "Exit_Value": 538.0,

            "Profit_Loss": 36.0,

            "Capital_Before": 1000.0,

            "Capital_After": 1036.0,
        }])

    def calculate(self, trades=None):

        if trades is None:
            trades = self.trades

        return calculate_stock_equity(

            "TEST.NS",

            1000.0,

            self.market,

            trades,

            self.dates,
        )

    def test_initial_equity(self):

        result = self.calculate()

        self.assertAlmostEqual(

            result["Equity"].iloc[0],

            1000.0,
        )

    def test_cash_after_purchase(self):

        result = self.calculate()

        self.assertAlmostEqual(

            result["Cash"].iloc[1],

            498.0,
        )

    def test_market_value(self):

        result = self.calculate()

        self.assertAlmostEqual(

            result["Market_Value"].iloc[1],

            525.0,
        )

    def test_unrealized_profit(self):

        result = self.calculate()

        self.assertAlmostEqual(

            result["Unrealized_PnL"].iloc[1],

            23.0,
        )

    def test_final_equity(self):

        result = self.calculate()

        self.assertAlmostEqual(

            result["Equity"].iloc[-1],

            1036.0,
        )

    def test_no_trades(self):

        result = self.calculate(

            self.trades.iloc[0:0]
        )

        self.assertTrue(

            (result["Equity"] == 1000).all()
        )

    def test_same_day_exit(self):

        trades = self.trades.copy()

        trades["Exit_Date"] = self.dates[1]

        result = self.calculate(trades)

        self.assertAlmostEqual(

            result["Equity"].iloc[1],

            1036.0,
        )

        self.assertEqual(

            result["Open_Position"].iloc[1],

            0,
        )

    def test_portfolio_returns(self):

        stock_summary = pd.DataFrame([{

            "ticker": "TEST.NS",

            "initial_capital": 1000.0,

            "final_capital": 1036.0,
        }])

        portfolio, _ = build_portfolio(

            self.market,

            self.trades,

            stock_summary,

            self.dates,
        )

        validate_portfolio(

            portfolio,

            {
                "initial_capital": 1000.0,
                "final_capital": 1036.0,
            },
        )

        self.assertAlmostEqual(

            portfolio[
                "Cumulative_Return_Pct"
            ].iloc[-1],

            3.6,
        )


if __name__ == "__main__":
    unittest.main()
