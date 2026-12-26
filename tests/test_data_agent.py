
import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.agents import AgentState, AgentStatus

from src.agents.data_agent import DataAgent


class TestDataAgent(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()

        self.addCleanup(
            self.temp_dir.cleanup
        )

        self.agent = DataAgent(

            data_dir=self.temp_dir.name
        )

        self.state = AgentState(

            query="Analyse Reliance",

            ticker="RELIANCE.NS",
        )

        today = (

            pd.Timestamp.now(tz="Asia/Kolkata")

            .tz_localize(None)

            .normalize()
        )

        dates = pd.bdate_range(

            end=today - pd.Timedelta(days=1),

            periods=30,
        )

        self.df = pd.DataFrame({

            "Date": dates,

            "Open": [100.0] * 30,

            "High": [120.0] * 30,

            "Low": [90.0] * 30,

            "Close": [

                100 + i * 0.5

                for i in range(30)
            ],

            "Volume": [100000] * 30,
        })

        self.local_path = (

            Path(self.temp_dir.name)

            / "RELIANCE.NS_clean.csv"
        )

        self.df.to_csv(

            self.local_path,

            index=False,
        )

    def test_agent_name(self):

        self.assertEqual(

            self.agent.name,

            "data_agent",
        )

    def test_supported_ticker(self):

        self.agent.validate_request(

            "RELIANCE.NS",

            "1y",

            "auto",
        )

    def test_invalid_ticker(self):

        with self.assertRaises(ValueError):

            self.agent.validate_request(

                "INVALID.NS",

                "1y",

                "auto",
            )

    def test_invalid_period(self):

        with self.assertRaises(ValueError):

            self.agent.validate_request(

                "RELIANCE.NS",

                "100y",

                "auto",
            )

    def test_invalid_source(self):

        with self.assertRaises(ValueError):

            self.agent.validate_request(

                "RELIANCE.NS",

                "1y",

                "unknown",
            )

    def test_local_data_loading(self):

        df = self.agent.load_local_data(

            "RELIANCE.NS"
        )

        self.assertEqual(len(df), 30)

    def test_missing_local_data(self):

        with self.assertRaises(FileNotFoundError):

            self.agent.load_local_data(

                "TCS.NS"
            )

    def test_clean_valid_data(self):

        df, quality = self.agent.clean_data(

            self.df
        )

        self.assertEqual(len(df), 30)

        self.assertEqual(

            quality["quality_score_pct"],

            100,
        )

    def test_duplicate_dates(self):

        duplicated = pd.concat(

            [self.df, self.df.iloc[[0]]],

            ignore_index=True,
        )

        df, quality = self.agent.clean_data(

            duplicated
        )

        self.assertEqual(len(df), 30)

        self.assertEqual(

            quality["removed_rows"],

            1,
        )

    def test_invalid_prices(self):

        df = self.df.copy()

        df.loc[0, "Close"] = -10

        cleaned, quality = self.agent.clean_data(df)

        self.assertEqual(len(cleaned), 29)

    def test_invalid_ohlc(self):

        df = self.df.copy()

        df.loc[0, "High"] = 50

        cleaned, quality = self.agent.clean_data(df)

        self.assertEqual(len(cleaned), 29)

    def test_missing_values(self):

        df = self.df.copy()

        df.loc[0, "Close"] = None

        cleaned, quality = self.agent.clean_data(df)

        self.assertEqual(len(cleaned), 29)

    def test_missing_column(self):

        df = self.df.drop(columns=["Volume"])

        with self.assertRaises(ValueError):

            self.agent.clean_data(df)

    def test_empty_valid_dataset(self):

        df = self.df.copy()

        df["Close"] = -1

        with self.assertRaises(ValueError):

            self.agent.clean_data(df)

    def test_market_summary(self):

        df, _ = self.agent.clean_data(self.df)

        summary = self.agent.calculate_summary(df)

        self.assertAlmostEqual(

            summary["latest_close"],

            114.5,
        )

        self.assertAlmostEqual(

            summary["period_return_pct"],

            14.5,
        )

    def test_adjusted_price_basis(self):

        df = self.df.copy()

        df["Adj Close"] = df["Close"] * 0.9

        prices, basis = self.agent.get_return_prices(df)

        self.assertEqual(basis, "Adj Close")

    def test_serialization(self):

        df, _ = self.agent.clean_data(self.df)

        records = self.agent.serialize_records(df)

        self.assertEqual(len(records), 30)

        json.dumps(records, allow_nan=False)

    def test_local_agent_execution(self):

        self.state.update_context(

            "data_source",

            "local",
        )

        result = self.agent.run(self.state)

        self.assertEqual(

            result.status,

            AgentStatus.SUCCESS,
        )

        self.assertEqual(

            result.data["actual_source"],

            "local",
        )

    @patch.object(DataAgent, "download_data")

    def test_online_execution(self, mock_download):

        mock_download.return_value = self.df

        self.state.update_context(

            "data_source",

            "online",
        )

        result = self.agent.run(self.state)

        self.assertEqual(

            result.status,

            AgentStatus.SUCCESS,
        )

        self.assertEqual(

            result.data["actual_source"],

            "online",
        )

    @patch.object(DataAgent, "download_data")

    def test_automatic_fallback(self, mock_download):

        mock_download.side_effect = RuntimeError(

            "Simulated internet failure"
        )

        result = self.agent.run(self.state)

        self.assertEqual(

            result.status,

            AgentStatus.SUCCESS,
        )

        self.assertEqual(

            result.data["actual_source"],

            "local",
        )

    @patch.object(DataAgent, "download_data")

    def test_invalid_online_fallback(self, mock_download):

        mock_download.return_value = pd.DataFrame()

        result = self.agent.run(self.state)

        self.assertEqual(

            result.status,

            AgentStatus.SUCCESS,
        )

        self.assertEqual(

            result.data["actual_source"],

            "local",
        )

    @patch.object(DataAgent, "download_data")

    def test_both_sources_fail(self, mock_download):

        mock_download.side_effect = RuntimeError(

            "Internet unavailable"
        )

        self.local_path.unlink()

        result = self.agent.run(self.state)

        self.assertEqual(

            result.status,

            AgentStatus.FAILED,
        )

        self.assertTrue(

            self.state.has_errors()
        )

    def test_shared_state_integration(self):

        self.state.update_context(

            "data_source",

            "local",
        )

        self.agent.run(self.state)

        data = self.state.get_agent_data(

            "data_agent"
        )

        self.assertEqual(

            data["ticker"],

            "RELIANCE.NS",
        )

        self.assertEqual(

            len(data["historical_data"]),

            30,
        )

        json.loads(self.state.to_json())


if __name__ == "__main__":

    unittest.main()
