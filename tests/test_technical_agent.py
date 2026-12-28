
import json
import unittest

import numpy as np
import pandas as pd

from src.agents import (
    AgentState,
    AgentResult,
    AgentStatus,
)

from src.agents.technical_agent import TechnicalAgent


class TestTechnicalAgent(unittest.TestCase):

    def setUp(self):

        self.agent = TechnicalAgent()

        self.state = AgentState(
            query="Technical analysis of Reliance",
            ticker="RELIANCE.NS",
        )

        prices = np.linspace(
            100, 200, 250
        )

        self.df = pd.DataFrame({

            "Date": pd.bdate_range(
                end="2025-12-31",
                periods=250,
            ),

            "Open": prices,

            "High": prices + 2,

            "Low": prices - 2,

            "Close": prices,

            "Volume": [100000] * 250,
        })

    def records(self, df=None):

        if df is None:
            df = self.df

        df = df.copy()

        df["Date"] = (
            df["Date"].dt.strftime("%Y-%m-%d")
        )

        return json.loads(
            df.to_json(orient="records")
        )

    def add_data_agent_result(self):

        self.state.add_result(

            AgentResult(

                agent_name="data_agent",

                status=AgentStatus.SUCCESS,

                data={
                    "ticker": "RELIANCE.NS",
                    "actual_source": "local",
                    "historical_data": self.records(),
                    "summary": {
                        "potentially_stale": True
                    },
                    "warnings": [],
                },
            )
        )

    def indicators(self, df=None):

        prepared = self.agent.prepare_data(
            self.records(df)
        )

        calculated = self.agent.calculate_indicators(
            prepared
        )

        return self.agent.extract_latest_indicators(
            calculated
        )

    def test_agent_name(self):

        self.assertEqual(
            self.agent.name,
            "technical_agent",
        )

    def test_safe_number(self):

        self.assertEqual(
            self.agent.safe_number("25.5"),
            25.5,
        )

    def test_invalid_number(self):

        self.assertIsNone(
            self.agent.safe_number(float("nan"))
        )

    def test_prepare_data(self):

        result = self.agent.prepare_data(
            self.records()
        )

        self.assertEqual(len(result), 250)

    def test_insufficient_data(self):

        with self.assertRaises(ValueError):

            self.agent.prepare_data(
                self.records(self.df.head(20))
            )

    def test_missing_column(self):

        df = self.df.drop(columns=["Volume"])

        with self.assertRaises(ValueError):

            self.agent.prepare_data(
                self.records(df)
            )

    def test_duplicate_dates(self):

        df = pd.concat([
            self.df,
            self.df.iloc[[0]],
        ])

        result = self.agent.prepare_data(
            self.records(df)
        )

        self.assertEqual(len(result), 250)

    def test_invalid_price(self):

        df = self.df.copy()

        df.loc[0, "Close"] = -10

        result = self.agent.prepare_data(
            self.records(df)
        )

        self.assertEqual(len(result), 249)

    def test_sma_20(self):

        result = self.indicators()

        self.assertAlmostEqual(
            result["SMA_20"],
            self.df["Close"].tail(20).mean(),
            places=3,
        )

    def test_sma_200(self):

        result = self.indicators()

        self.assertIsNotNone(
            result["SMA_200"]
        )

    def test_sma_200_unavailable(self):

        result = self.indicators(
            self.df.tail(100)
        )

        self.assertIsNone(
            result["SMA_200"]
        )

    def test_rsi_rising_prices(self):

        rsi = self.agent.calculate_rsi(
            pd.Series(range(1, 101))
        )

        self.assertEqual(
            rsi.iloc[-1], 100
        )

    def test_rsi_falling_prices(self):

        rsi = self.agent.calculate_rsi(
            pd.Series(range(100, 0, -1))
        )

        self.assertEqual(
            rsi.iloc[-1], 0
        )

    def test_rsi_flat_prices(self):

        rsi = self.agent.calculate_rsi(
            pd.Series([100.0] * 100)
        )

        self.assertEqual(
            rsi.iloc[-1], 50
        )

    def test_macd(self):

        result = self.indicators()

        self.assertGreater(
            result["MACD"], 0
        )

    def test_bollinger_bands(self):

        result = self.indicators()

        self.assertGreater(
            result["BB_Upper"],
            result["BB_Lower"],
        )

    def test_atr(self):

        result = self.indicators()

        self.assertAlmostEqual(
            result["ATR_14"],
            4.0,
        )

    def test_relative_volume(self):

        result = self.indicators()

        self.assertAlmostEqual(
            result["Relative_Volume"],
            1.0,
        )

    def test_zero_volume(self):

        df = self.df.copy()

        df["Volume"] = 0

        result = self.indicators(df)

        self.assertIsNone(
            result["Relative_Volume"]
        )

    def test_support_resistance(self):

        result = self.indicators()

        previous = self.df.iloc[-21:-1]

        self.assertAlmostEqual(
            result["Support_20"],
            previous["Low"].min(),
            places=3,
        )

        self.assertAlmostEqual(
            result["Resistance_20"],
            previous["High"].max(),
            places=3,
        )

    def test_bullish_trend(self):

        result = self.agent.analyse_trend(
            self.indicators()
        )

        self.assertEqual(
            result["overall_trend"],
            "BULLISH",
        )

    def test_bearish_trend(self):

        df = self.df.copy()

        prices = np.linspace(
            200, 100, 250
        )

        df["Open"] = prices

        df["Close"] = prices

        df["High"] = prices + 2

        df["Low"] = prices - 2

        result = self.agent.analyse_trend(
            self.indicators(df)
        )

        self.assertEqual(
            result["overall_trend"],
            "BEARISH",
        )

    def test_bullish_signal(self):

        indicators = {
            "Close": 200,
            "SMA_20": 190,
            "SMA_50": 180,
            "SMA_200": 150,
            "RSI_14": 60,
            "MACD_Histogram": 2,
            "ROC_10": 5,
        }

        result = self.agent.generate_signal(
            indicators
        )

        self.assertEqual(
            result["signal"],
            "BULLISH",
        )

        self.assertEqual(
            result["technical_score"],
            100,
        )

    def test_bearish_signal(self):

        indicators = {
            "Close": 100,
            "SMA_20": 110,
            "SMA_50": 120,
            "SMA_200": 150,
            "RSI_14": 40,
            "MACD_Histogram": -2,
            "ROC_10": -5,
        }

        result = self.agent.generate_signal(
            indicators
        )

        self.assertEqual(
            result["signal"],
            "BEARISH",
        )

    def test_insufficient_signal_coverage(self):

        indicators = {
            "Close": 100,
            "SMA_20": None,
            "SMA_50": None,
            "SMA_200": None,
            "RSI_14": None,
            "MACD_Histogram": None,
            "ROC_10": None,
        }

        result = self.agent.generate_signal(
            indicators
        )

        self.assertEqual(
            result["signal"],
            "INSUFFICIENT_DATA",
        )

    def test_crossover(self):

        df = pd.DataFrame({
            "MACD": [-1, 2],
            "MACD_Signal": [0, 1],
            "SMA_50": [99, 101],
            "SMA_200": [100, 100],
        })

        result = self.agent.detect_crossovers(df)

        self.assertEqual(
            result["macd_crossover"],
            "BULLISH_CROSSOVER",
        )

        self.assertEqual(
            result["sma_50_200_crossover"],
            "BULLISH_CROSSOVER",
        )

    def test_missing_data_agent(self):

        result = self.agent.run(self.state)

        self.assertEqual(
            result.status,
            AgentStatus.FAILED,
        )

    def test_successful_execution(self):

        self.add_data_agent_result()

        result = self.agent.run(self.state)

        self.assertEqual(
            result.status,
            AgentStatus.SUCCESS,
        )

        self.assertIn(
            "technical_signal",
            result.data,
        )

    def test_json_serialization(self):

        self.add_data_agent_result()

        self.agent.run(self.state)

        output = json.loads(
            self.state.to_json()
        )

        self.assertEqual(
            output["statuses"]["technical_agent"],
            "success",
        )

    def test_no_future_data_dependency(self):

        prepared = self.agent.prepare_data(
            self.records()
        )

        full = self.agent.calculate_indicators(
            prepared
        )

        truncated = self.agent.calculate_indicators(
            prepared.iloc[:220]
        )

        columns = [
            "SMA_20",
            "SMA_50",
            "SMA_200",
            "RSI_14",
            "MACD",
            "ATR_14",
            "Support_20",
            "Resistance_20",
        ]

        pd.testing.assert_series_equal(
            full.iloc[219][columns],
            truncated.iloc[-1][columns],
        )


if __name__ == "__main__":

    unittest.main()
