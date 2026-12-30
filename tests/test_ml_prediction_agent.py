
import json
import tempfile
import unittest

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from src.agents import (
    AgentState,
    AgentResult,
    AgentStatus,
)

from src.agents.ml_prediction_agent import (
    MLPredictionAgent,
)


class TestMLPredictionAgent(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()

        self.addCleanup(self.temp_dir.cleanup)

        self.model_path = (
            Path(self.temp_dir.name) / "model.joblib"
        )

        X = pd.DataFrame({

            "Return_1D": [
                -0.05, -0.03, -0.01,
                0.01, 0.03, 0.05,
            ],

            "Momentum": [
                -5, -3, -1, 1, 3, 5,
            ],
        })

        y = [0, 0, 0, 1, 1, 1]

        model = LogisticRegression()

        model.fit(X, y)

        joblib.dump(model, self.model_path)

        self.state = AgentState(
            query="Predict Reliance price direction",
            ticker="RELIANCE.NS",
        )

        self.state.add_result(

            AgentResult(

                agent_name="data_agent",

                status=AgentStatus.SUCCESS,

                data={

                    "ticker": "RELIANCE.NS",

                    "actual_source": "local",

                    "historical_data": [

                        {
                            "Date": "2026-01-01",
                            "Close": 100,
                        },

                        {
                            "Date": "2026-01-02",
                            "Close": 103,
                        },
                    ],

                    "warnings": [],
                },
            )
        )

        self.agent = MLPredictionAgent(

            model_path=self.model_path,

            feature_builder=self.build_features,

            metadata={
                "holdout_roc_auc": 0.48
            },
        )

    @staticmethod
    def build_features(history, ticker):

        return pd.DataFrame({

            "Return_1D": [
                history["Close"].pct_change().iloc[-1]
            ],

            "Momentum": [3.0],
        })

    def test_agent_name(self):

        self.assertEqual(
            self.agent.name,
            "ml_prediction_agent",
        )

    def test_model_loading(self):

        model = self.agent.load_model()

        self.assertIsNotNone(model)

    def test_model_caching(self):

        first = self.agent.load_model()

        second = self.agent.load_model()

        self.assertIs(first, second)

    def test_missing_model(self):

        self.agent.model_path = Path(
            self.temp_dir.name
        ) / "missing.joblib"

        with self.assertRaises(FileNotFoundError):

            self.agent.load_model()

    def test_feature_names(self):

        model = self.agent.load_model()

        self.assertEqual(

            self.agent.get_feature_names(model),

            ["Return_1D", "Momentum"],
        )

    def test_feature_schema_mismatch(self):

        self.agent.feature_names = [
            "Momentum",
            "Return_1D",
        ]

        model = self.agent.load_model()

        with self.assertRaises(ValueError):

            self.agent.get_feature_names(model)

    def test_feature_preparation(self):

        model = self.agent.load_model()

        features, date, data = (
            self.agent.prepare_features(
                self.state, model
            )
        )

        self.assertEqual(features.shape, (1, 2))

        self.assertEqual(date, "2026-01-02")

    def test_feature_ordering(self):

        self.agent.feature_builder = (
            lambda history, ticker: pd.DataFrame({

                "Momentum": [3],

                "Return_1D": [0.03],
            })
        )

        model = self.agent.load_model()

        features, _, _ = self.agent.prepare_features(
            self.state, model
        )

        self.assertEqual(

            list(features.columns),

            ["Return_1D", "Momentum"],
        )

    def test_missing_feature(self):

        self.agent.feature_builder = (
            lambda history, ticker: pd.DataFrame({
                "Momentum": [3]
            })
        )

        result = self.agent.run(self.state)

        self.assertEqual(
            result.status,
            AgentStatus.FAILED,
        )

    def test_nan_feature(self):

        self.agent.feature_builder = (
            lambda history, ticker: pd.DataFrame({

                "Return_1D": [np.nan],

                "Momentum": [3],
            })
        )

        result = self.agent.run(self.state)

        self.assertEqual(
            result.status,
            AgentStatus.FAILED,
        )

    def test_multiple_prediction_rows(self):

        self.agent.feature_builder = (
            lambda history, ticker: pd.DataFrame({

                "Return_1D": [0.01, 0.03],

                "Momentum": [1, 3],
            })
        )

        result = self.agent.run(self.state)

        self.assertEqual(
            result.status,
            AgentStatus.FAILED,
        )

    def test_prediction_probabilities(self):

        model = self.agent.load_model()

        features, _, _ = self.agent.prepare_features(
            self.state, model
        )

        result = self.agent.predict(
            model, features
        )

        self.assertAlmostEqual(

            result["up_probability_pct"]
            + result["non_up_probability_pct"],

            100,

            places=3,
        )

    def test_prediction_horizon(self):

        result = self.agent.run(self.state)

        self.assertEqual(

            result.data["prediction"][
                "prediction_horizon_sessions"
            ],

            5,
        )

    def test_missing_data_agent(self):

        state = AgentState(
            query="Predict stock",
            ticker="RELIANCE.NS",
        )

        result = self.agent.run(state)

        self.assertEqual(
            result.status,
            AgentStatus.FAILED,
        )

    def test_shap_disabled(self):

        result = self.agent.run(self.state)

        self.assertEqual(

            result.data["explainability"]["status"],

            "disabled",
        )

    def test_successful_execution(self):

        result = self.agent.run(self.state)

        self.assertEqual(
            result.status,
            AgentStatus.SUCCESS,
        )

        self.assertIn(
            "prediction",
            result.data,
        )

    def test_research_only(self):

        result = self.agent.run(self.state)

        self.assertTrue(
            result.data["research_only"]
        )

        self.assertFalse(
            result.data["live_trading_approved"]
        )

    def test_weak_model_warning(self):

        result = self.agent.run(self.state)

        self.assertTrue(

            any(
                "ROC-AUC" in warning

                for warning in result.data["warnings"]
            )
        )

    def test_json_serialization(self):

        self.agent.run(self.state)

        output = json.loads(
            self.state.to_json()
        )

        self.assertEqual(

            output["statuses"][
                "ml_prediction_agent"
            ],

            "success",
        )


if __name__ == "__main__":

    unittest.main()
