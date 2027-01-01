
import json
import unittest

import numpy as np
import pandas as pd

from src.agents import (
    AgentState,
    AgentResult,
    AgentStatus,
)

from src.agents.risk_agent import RiskAgent


class TestRiskAgent(unittest.TestCase):

    def setUp(self):

        self.agent = RiskAgent()

        self.state = AgentState(
            query="Analyse Reliance risk",
            ticker="RELIANCE.NS",
        )

        rng = np.random.default_rng(42)

        prices = 100 * np.cumprod(
            1 + rng.normal(0.0005, 0.015, 250)
        )

        dates = pd.bdate_range(
            end="2026-12-30",
            periods=250,
        )

        self.records = [

            {
                "Date": date.strftime("%Y-%m-%d"),
                "Close": float(price),
            }

            for date, price in zip(dates, prices)
        ]

    def add_data(self):

        self.state.add_result(

            AgentResult(

                agent_name="data_agent",

                status=AgentStatus.SUCCESS,

                data={

                    "ticker": "RELIANCE.NS",

                    "actual_source": "local",

                    "historical_data": self.records,

                    "warnings": [],
                },
            )
        )

    def test_agent_name(self):

        self.assertEqual(
            self.agent.name,
            "risk_agent",
        )

    def test_prepare_data(self):

        df, basis = self.agent.prepare_data(
            self.records
        )

        self.assertEqual(len(df), 250)

        self.assertEqual(basis, "Close")

    def test_adjusted_prices(self):

        for record in self.records:

            record["Adj Close"] = (
                record["Close"] * 0.9
            )

        _, basis = self.agent.prepare_data(
            self.records
        )

        self.assertEqual(basis, "Adj Close")

    def test_insufficient_history(self):

        with self.assertRaises(ValueError):

            self.agent.prepare_data(
                self.records[:10]
            )

    def test_invalid_prices(self):

        self.records[0]["Close"] = -100

        with self.assertRaises(ValueError):

            self.agent.prepare_data(
                self.records
            )

    def test_duplicate_dates(self):

        self.records.append(
            self.records[0].copy()
        )

        with self.assertRaises(ValueError):

            self.agent.prepare_data(
                self.records
            )

    def test_daily_returns(self):

        prices = pd.Series(
            [100, 110, 99]
        )

        returns = self.agent.calculate_returns(
            prices
        )

        self.assertAlmostEqual(
            returns.iloc[0], 0.10
        )

        self.assertAlmostEqual(
            returns.iloc[1], -0.10
        )

    def test_volatility(self):

        returns = pd.Series(
            [0.01, -0.01, 0.02, -0.02]
        )

        result = self.agent.calculate_volatility(
            returns
        )

        expected = (
            returns.std(ddof=1) * np.sqrt(252)
        )

        self.assertAlmostEqual(result, expected)

    def test_maximum_drawdown(self):

        prices = pd.Series(
            [100, 120, 90, 110]
        )

        maximum, _ = (
            self.agent.calculate_drawdown(prices)
        )

        self.assertAlmostEqual(maximum, 0.25)

    def test_zero_drawdown(self):

        prices = pd.Series(
            [100, 110, 120]
        )

        maximum, _ = (
            self.agent.calculate_drawdown(prices)
        )

        self.assertEqual(maximum, 0)

    def test_var(self):

        returns = pd.Series(
            [-0.05, -0.03, -0.01, 0.01, 0.03]
        )

        var = self.agent.calculate_var(returns)

        self.assertAlmostEqual(var, 0.046)

    def test_cvar(self):

        returns = pd.Series(
            [-0.05, -0.03, -0.01, 0.01, 0.03]
        )

        cvar = self.agent.calculate_cvar(returns)

        self.assertAlmostEqual(cvar, 0.05)

    def test_cvar_at_least_var(self):

        returns = pd.Series(
            [-0.10, -0.05, -0.02, 0.01, 0.03]
        )

        self.assertGreaterEqual(

            self.agent.calculate_cvar(returns),

            self.agent.calculate_var(returns),
        )

    def test_sharpe_zero_volatility(self):

        returns = pd.Series(
            [0.01] * 100
        )

        self.assertIsNone(
            self.agent.calculate_sharpe(returns)
        )

    def test_sortino_no_downside(self):

        returns = pd.Series(
            [0.01] * 100
        )

        self.assertIsNone(
            self.agent.calculate_sortino(returns)
        )

    def test_low_risk(self):

        result = self.agent.classify_risk(
            10, 5, 1
        )

        self.assertEqual(
            result["risk_level"], "LOW"
        )

    def test_moderate_risk(self):

        result = self.agent.classify_risk(
            25, 15, 2
        )

        self.assertEqual(
            result["risk_level"], "MODERATE"
        )

    def test_high_risk(self):

        result = self.agent.classify_risk(
            40, 30, 4
        )

        self.assertEqual(
            result["risk_level"], "HIGH"
        )

    def test_single_severe_metric(self):

        result = self.agent.classify_risk(
            10, 40, 1
        )

        self.assertEqual(
            result["risk_level"], "HIGH"
        )

    def test_missing_data_agent(self):

        result = self.agent.run(self.state)

        self.assertEqual(
            result.status,
            AgentStatus.FAILED,
        )

    def test_successful_execution(self):

        self.add_data()

        result = self.agent.run(self.state)

        self.assertEqual(
            result.status,
            AgentStatus.SUCCESS,
        )

        self.assertIn(
            "risk_metrics",
            result.data,
        )

    def test_research_only(self):

        self.add_data()

        result = self.agent.run(self.state)

        self.assertTrue(
            result.data["research_only"]
        )

        self.assertFalse(
            result.data["live_trading_approved"]
        )

    def test_json_serialization(self):

        self.add_data()

        self.agent.run(self.state)

        output = json.loads(
            self.state.to_json()
        )

        self.assertEqual(
            output["statuses"]["risk_agent"],
            "success",
        )


if __name__ == "__main__":

    unittest.main()
