
import json
import unittest

from unittest.mock import patch

import numpy as np
import pandas as pd

from src.agents import AgentState, AgentStatus
from src.agents.portfolio_agent import PortfolioAgent


class TestPortfolioAgent(unittest.TestCase):

    def setUp(self):

        self.agent = PortfolioAgent()

        self.state = AgentState(
            query="Optimize NSE portfolio",
            ticker="RELIANCE.NS",
        )

        self.state.update_context(
            "investment_capital", 500000
        )

        rng = np.random.default_rng(42)

        dates = pd.bdate_range(
            end="2026-12-31", periods=300
        )

        self.market_data = {}

        for i, ticker in enumerate(self.agent.TICKERS):

            daily_returns = rng.normal(
                0.0004 + i * 0.0001,
                0.01 + i * 0.003,
                len(dates),
            )

            prices = 100 * np.cumprod(
                1 + daily_returns
            )

            self.market_data[ticker] = {
                "ticker": ticker,
                "historical_data": [
                    {
                        "Date": date.strftime("%Y-%m-%d"),
                        "Close": float(price),
                    }
                    for date, price in zip(dates, prices)
                ],
                "summary": {
                    "potentially_stale": False
                },
                "warnings": [],
            }

    def statistics(self):

        prices, _ = self.agent.prepare_prices(
            self.market_data
        )

        return self.agent.calculate_statistics(prices)

    def test_agent_name(self):

        self.assertEqual(
            self.agent.name, "portfolio_agent"
        )

    def test_stock_universe(self):

        self.assertEqual(
            len(self.agent.TICKERS), 5
        )

    def test_prepare_prices(self):

        prices, _ = self.agent.prepare_prices(
            self.market_data
        )

        self.assertEqual(prices.shape, (300, 5))

    def test_missing_stock(self):

        self.market_data.pop("TCS.NS")

        with self.assertRaises(ValueError):
            self.agent.prepare_prices(self.market_data)

    def test_invalid_price(self):

        self.market_data["TCS.NS"][
            "historical_data"
        ][0]["Close"] = -10

        with self.assertRaises(ValueError):
            self.agent.prepare_prices(self.market_data)

    def test_duplicate_dates(self):

        records = self.market_data["TCS.NS"][
            "historical_data"
        ]

        records.append(records[0].copy())

        with self.assertRaises(ValueError):
            self.agent.prepare_prices(self.market_data)

    def test_insufficient_history(self):

        self.market_data["TCS.NS"][
            "historical_data"
        ] = self.market_data["TCS.NS"][
            "historical_data"
        ][:10]

        with self.assertRaises(ValueError):
            self.agent.prepare_prices(self.market_data)

    def test_common_date_alignment(self):

        self.market_data["TCS.NS"][
            "historical_data"
        ].pop(10)

        prices, _ = self.agent.prepare_prices(
            self.market_data
        )

        self.assertEqual(len(prices), 299)

    def test_adjusted_prices(self):

        for record in self.market_data["TCS.NS"][
            "historical_data"
        ]:
            record["Adj Close"] = record["Close"] * 0.9

        _, basis = self.agent.prepare_prices(
            self.market_data
        )

        self.assertEqual(
            basis["TCS.NS"], "Adj Close"
        )

    def test_return_observations(self):

        returns, _, _, _ = self.statistics()

        self.assertEqual(returns.shape, (299, 5))

    def test_covariance_matrix(self):

        _, _, covariance, _ = self.statistics()

        self.assertEqual(covariance.shape, (5, 5))

        np.testing.assert_allclose(
            covariance.to_numpy(),
            covariance.to_numpy().T,
        )

    def test_correlation_matrix(self):

        _, _, _, correlation = self.statistics()

        np.testing.assert_allclose(
            np.diag(correlation), np.ones(5)
        )

    def test_equal_weights(self):

        weights = np.full(5, 0.2)

        self.agent.validate_weights(weights)

        self.assertAlmostEqual(weights.sum(), 1)

    def test_invalid_weight_sum(self):

        with self.assertRaises(ValueError):
            self.agent.validate_weights(
                [0.1, 0.1, 0.1, 0.1, 0.1]
            )

    def test_negative_weight(self):

        with self.assertRaises(ValueError):
            self.agent.validate_weights(
                [-0.1, 0.3, 0.3, 0.3, 0.2]
            )

    def test_maximum_weight(self):

        with self.assertRaises(ValueError):
            self.agent.validate_weights(
                [0.6, 0.1, 0.1, 0.1, 0.1]
            )

    def test_portfolio_metrics(self):

        _, mu, covariance, _ = self.statistics()

        metrics = self.agent.portfolio_metrics(
            np.full(5, 0.2), mu, covariance
        )

        self.assertGreater(
            metrics["estimated_annual_volatility_pct"],
            0,
        )

    def test_minimum_variance(self):

        _, mu, covariance, _ = self.statistics()

        weights = self.agent.optimize(
            mu, covariance, "minimum_variance"
        )

        equal = np.full(5, 0.2)

        optimized_variance = (
            weights @ covariance.to_numpy() @ weights
        )

        equal_variance = (
            equal @ covariance.to_numpy() @ equal
        )

        self.assertLessEqual(
            optimized_variance,
            equal_variance + 1e-8,
        )

    def test_maximum_sharpe(self):

        _, mu, covariance, _ = self.statistics()

        weights = self.agent.optimize(
            mu, covariance, "maximum_sharpe"
        )

        self.agent.validate_weights(weights)

        optimized = self.agent.portfolio_metrics(
            weights, mu, covariance
        )

        equal = self.agent.portfolio_metrics(
            np.full(5, 0.2), mu, covariance
        )

        self.assertGreaterEqual(
            optimized["estimated_sharpe_ratio"] + 1e-4,
            equal["estimated_sharpe_ratio"],
        )

    def test_allocation_amount(self):

        _, mu, covariance, _ = self.statistics()

        result = self.agent.build_allocation(
            np.full(5, 0.2),
            mu,
            covariance,
            500000,
        )

        total = sum(
            item["allocated_amount"]
            for item in result["allocation"].values()
        )

        self.assertAlmostEqual(total, 500000)

    def test_zero_variance_sharpe(self):

        result = self.agent.portfolio_metrics(
            np.full(5, 0.2),
            np.full(5, 0.1),
            np.zeros((5, 5)),
        )

        self.assertIsNone(
            result["estimated_sharpe_ratio"]
        )

    def test_invalid_capital(self):

        self.state.update_context(
            "investment_capital", -100
        )

        result = self.agent.run(self.state)

        self.assertEqual(
            result.status, AgentStatus.FAILED
        )

    @patch.object(PortfolioAgent, "collect_market_data")
    def test_successful_execution(self, mock_collect):

        mock_collect.return_value = (
            self.market_data, {}
        )

        result = self.agent.run(self.state)

        self.assertEqual(
            result.status, AgentStatus.SUCCESS
        )

        self.assertEqual(
            len(result.data["portfolio_strategies"]), 3
        )

    @patch.object(PortfolioAgent, "collect_market_data")
    def test_research_only(self, mock_collect):

        mock_collect.return_value = (
            self.market_data, {}
        )

        result = self.agent.run(self.state)

        self.assertTrue(result.data["research_only"])

        self.assertFalse(
            result.data["live_trading_approved"]
        )

    @patch.object(PortfolioAgent, "collect_market_data")
    def test_json_serialization(self, mock_collect):

        mock_collect.return_value = (
            self.market_data, {}
        )

        self.agent.run(self.state)

        output = json.loads(self.state.to_json())

        self.assertEqual(
            output["statuses"]["portfolio_agent"],
            "success",
        )


if __name__ == "__main__":
    unittest.main()
