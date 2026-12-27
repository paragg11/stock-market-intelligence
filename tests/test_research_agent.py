
import json
import unittest

from unittest.mock import patch

from src.agents import (
    AgentState,
    AgentStatus,
    AgentResult,
)

from src.agents.research_agent import ResearchAgent


class TestResearchAgent(unittest.TestCase):

    def setUp(self):

        self.agent = ResearchAgent()

        self.state = AgentState(
            query="Research Reliance",
            ticker="RELIANCE.NS",
        )

        self.info = {

            "symbol": "RELIANCE.NS",

            "longName": "Example Company",

            "sector": "Energy",

            "industry": "Oil and Gas",

            "country": "India",

            "currency": "INR",

            "financialCurrency": "INR",

            "marketCap": 1000000000000,

            "trailingPE": 22.5,

            "forwardPE": 20.0,

            "priceToBook": 3.0,

            "trailingEps": 25.0,

            "returnOnEquity": 0.18,

            "returnOnAssets": 0.10,

            "profitMargins": 0.15,

            "operatingMargins": 0.20,

            "revenueGrowth": 0.12,

            "earningsGrowth": 0.10,

            "totalRevenue": 10000000000,

            "totalDebt": 500000000,

            "totalCash": 200000000,

            "debtToEquity": 60,

            "currentRatio": 1.5,

            "quickRatio": 1.2,

            "freeCashflow": 500000000,

            "operatingCashflow": 700000000,

            "currentPrice": 1500,

            "fiftyTwoWeekHigh": 1700,

            "fiftyTwoWeekLow": 1100,

            "beta": 1.1,
        }

    def assessment(self, ticker="RELIANCE.NS"):

        return self.agent.assess_fundamentals(

            ticker,

            self.agent.extract_company_profile(
                self.info
            ),

            self.agent.extract_valuation(
                self.info
            ),

            self.agent.extract_profitability(
                self.info
            ),

            self.agent.extract_growth(
                self.info
            ),

            self.agent.extract_financial_health(
                self.info
            ),
        )

    def test_agent_name(self):

        self.assertEqual(
            self.agent.name,
            "research_agent",
        )

    def test_safe_number(self):

        self.assertEqual(
            self.agent.safe_number("22.5"),
            22.5,
        )

    def test_invalid_number(self):

        self.assertIsNone(
            self.agent.safe_number("invalid")
        )

    def test_missing_number(self):

        self.assertIsNone(
            self.agent.safe_number(None)
        )

    def test_infinite_number(self):

        self.assertIsNone(
            self.agent.safe_number(float("inf"))
        )

    def test_nan_number(self):

        self.assertIsNone(
            self.agent.safe_number(float("nan"))
        )

    def test_percentage_conversion(self):

        self.assertEqual(
            self.agent.safe_percentage(0.18),
            18,
        )

    def test_valid_ticker(self):

        self.agent.validate_ticker("RELIANCE.NS")

    def test_invalid_ticker(self):

        with self.assertRaises(ValueError):

            self.agent.validate_ticker(
                "INVALID.NS"
            )

    def test_company_profile(self):

        profile = self.agent.extract_company_profile(
            self.info
        )

        self.assertEqual(
            profile["company_name"],
            "Example Company",
        )

    def test_valuation(self):

        valuation = self.agent.extract_valuation(
            self.info
        )

        self.assertEqual(
            valuation["trailing_pe"],
            22.5,
        )

    def test_profitability(self):

        result = self.agent.extract_profitability(
            self.info
        )

        self.assertEqual(
            result["return_on_equity_pct"],
            18,
        )

    def test_growth(self):

        result = self.agent.extract_growth(
            self.info
        )

        self.assertEqual(
            result["revenue_growth_pct"],
            12,
        )

    def test_debt_to_equity_units(self):

        result = (
            self.agent.extract_financial_health(
                self.info
            )
        )

        self.assertEqual(
            result["debt_to_equity_provider_pct"],
            60,
        )

    def test_positive_assessment(self):

        result = self.assessment()

        self.assertEqual(
            result["passed_checks"],
            8,
        )

        self.assertEqual(
            result["screening_score_pct"],
            100,
        )

    def test_negative_assessment(self):

        self.info.update({

            "trailingEps": -5,

            "returnOnEquity": -0.10,

            "profitMargins": -0.05,

            "revenueGrowth": -0.10,

            "earningsGrowth": -0.20,

            "freeCashflow": -100,

            "currentRatio": 0.5,

            "debtToEquity": 200,
        })

        result = self.assessment()

        self.assertEqual(
            result["failed_checks"],
            8,
        )

        self.assertEqual(
            result["screening_score_pct"],
            0,
        )

    def test_missing_metrics(self):

        self.info = {}

        result = self.assessment()

        self.assertEqual(
            result["assessment"],
            "INSUFFICIENT_DATA",
        )

        self.assertIsNone(
            result["screening_score_pct"]
        )

    def test_bank_specific_screening(self):

        result = self.assessment(
            ticker="HDFCBANK.NS"
        )

        self.assertTrue(
            result["financial_company"]
        )

        self.assertEqual(
            len(result["checks"]),
            5,
        )

        self.assertEqual(
            len(result["not_applicable_checks"]),
            3,
        )

    def test_negative_debt_to_equity(self):

        self.info["debtToEquity"] = -50

        result = self.assessment()

        self.assertFalse(
            result["checks"][
                "debt_to_equity_at_most_100_pct"
            ]
        )

    @patch.object(
        ResearchAgent,
        "fetch_fundamentals",
    )
    def test_successful_execution(self, mock_fetch):

        mock_fetch.return_value = self.info

        result = self.agent.run(self.state)

        self.assertEqual(
            result.status,
            AgentStatus.SUCCESS,
        )

        self.assertFalse(
            result.data["point_in_time_safe"]
        )

        self.assertFalse(
            result.data["live_trading_approved"]
        )

    @patch.object(
        ResearchAgent,
        "fetch_fundamentals",
    )
    def test_provider_failure(self, mock_fetch):

        mock_fetch.side_effect = RuntimeError(
            "Simulated provider failure"
        )

        result = self.agent.run(self.state)

        self.assertEqual(
            result.status,
            AgentStatus.FAILED,
        )

        self.assertTrue(
            self.state.has_errors()
        )

    @patch(
        "src.agents.research_agent.yf.Ticker"
    )
    def test_empty_provider_response(
        self,
        mock_ticker,
    ):

        mock_ticker.return_value.get_info.return_value = {}

        result = self.agent.run(self.state)

        self.assertEqual(
            result.status,
            AgentStatus.FAILED,
        )

    @patch(
        "src.agents.research_agent.yf.Ticker"
    )
    def test_symbol_mismatch(self, mock_ticker):

        mock_ticker.return_value.get_info.return_value = {
            "symbol": "TCS.NS"
        }

        result = self.agent.run(self.state)

        self.assertEqual(
            result.status,
            AgentStatus.FAILED,
        )

    @patch.object(
        ResearchAgent,
        "fetch_fundamentals",
    )
    def test_data_agent_integration(
        self,
        mock_fetch,
    ):

        mock_fetch.return_value = self.info

        self.state.add_result(

            AgentResult(

                agent_name="data_agent",

                status=AgentStatus.SUCCESS,

                data={

                    "summary": {

                        "latest_close": 1500,

                        "trading_records": 250,
                    },
                },
            )
        )

        result = self.agent.run(self.state)

        self.assertEqual(

            result.data["market_context"][
                "latest_close"
            ],

            1500,
        )

    @patch.object(
        ResearchAgent,
        "fetch_fundamentals",
    )
    def test_json_serialization(self, mock_fetch):

        mock_fetch.return_value = self.info

        self.agent.run(self.state)

        output = json.loads(
            self.state.to_json()
        )

        self.assertEqual(

            output["statuses"]["research_agent"],

            "success",
        )


if __name__ == "__main__":

    unittest.main()
