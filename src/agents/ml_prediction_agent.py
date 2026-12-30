
import logging
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .base_agent import BaseAgent
from .agent_state import AgentState


logger = logging.getLogger(__name__)


class MLPredictionAgent(BaseAgent):

    def __init__(
        self,
        model_path,
        feature_builder,
        feature_names=None,
        metadata=None,
        enable_shap=False,
    ):

        super().__init__(
            name="ml_prediction_agent",
            description=(
                "Predicts five-session stock price "
                "direction using a trained ML model."
            ),
        )

        self.model_path = Path(model_path)
        self.feature_builder = feature_builder
        self.feature_names = feature_names
        self.metadata = metadata or {}
        self.enable_shap = enable_shap
        self.model = None

    # ======================================
    # LOAD TRAINED MODEL
    # ======================================

    def load_model(self):

        if self.model is not None:
            return self.model

        if not self.model_path.is_file():

            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        # Load only trusted local model artifacts.

        model = joblib.load(self.model_path)

        if not callable(
            getattr(model, "predict_proba", None)
        ):

            raise TypeError(
                "Model must support predict_proba."
            )

        self.model = model

        return model

    # ======================================
    # VALIDATE FEATURE SCHEMA
    # ======================================

    def get_feature_names(self, model):

        stored_names = getattr(
            model, "feature_names_in_", None
        )

        supplied_names = (
            list(self.feature_names)
            if self.feature_names is not None
            else None
        )

        if stored_names is not None:

            stored_names = list(stored_names)

            if (
                supplied_names is not None
                and supplied_names != stored_names
            ):

                raise ValueError(
                    "Feature schema does not match "
                    "the trained model."
                )

            names = stored_names

        elif supplied_names is not None:

            names = supplied_names

        else:

            raise ValueError(
                "Original training feature names "
                "are required."
            )

        if not names or len(names) != len(set(names)):

            raise ValueError(
                "Invalid or duplicate feature names."
            )

        expected_count = getattr(
            model, "n_features_in_", None
        )

        if (
            expected_count is not None
            and len(names) != expected_count
        ):

            raise ValueError(
                "Incorrect number of model features."
            )

        forbidden = {
            "target_5d",
            "future_close_5d",
            "forward_return_5d",
        }

        for name in names:

            normalized = str(name).lower()

            if (
                normalized in forbidden
                or normalized.startswith("future_")
                or normalized.startswith("target_")
                or normalized.startswith("forward_")
            ):

                raise ValueError(
                    f"Potential target leakage: {name}"
                )

        return names

    # ======================================
    # PREPARE MODEL INPUT
    # ======================================

    def prepare_features(self, state, model):

        data = self.require_agent(
            state, "data_agent"
        )

        if data.get("ticker") != state.ticker:

            raise ValueError(
                "Data Agent ticker mismatch."
            )

        records = data.get("historical_data", [])

        if not records:

            raise ValueError(
                "Historical market data unavailable."
            )

        history = pd.DataFrame(records)

        if "Date" not in history.columns:

            raise ValueError(
                "Historical Date column missing."
            )

        history["Date"] = pd.to_datetime(
            history["Date"],
            errors="raise",
        )

        history = history.sort_values("Date")

        if history["Date"].duplicated().any():

            raise ValueError(
                "Duplicate historical dates."
            )

        # The supplied builder must reproduce
        # the original Phase C feature pipeline.

        features = self.feature_builder(
            history.copy(),
            state.ticker,
        )

        if not isinstance(features, pd.DataFrame):

            raise TypeError(
                "Feature builder must return "
                "a pandas DataFrame."
            )

        if len(features) != 1:

            raise ValueError(
                "Feature builder must return "
                "exactly one prediction row."
            )

        if features.columns.duplicated().any():

            raise ValueError(
                "Duplicate input feature columns."
            )

        names = self.get_feature_names(model)

        missing = set(names) - set(features.columns)

        if missing:

            raise ValueError(
                f"Missing model features: {sorted(missing)}"
            )

        features = features.loc[:, names].copy()

        for column in names:

            features[column] = pd.to_numeric(
                features[column],
                errors="raise",
            )

        if not np.isfinite(
            features.to_numpy(dtype=float)
        ).all():

            raise ValueError(
                "Model input contains missing "
                "or infinite values."
            )

        analysis_date = (
            history["Date"]
            .iloc[-1]
            .strftime("%Y-%m-%d")
        )

        return features, analysis_date, data

    # ======================================
    # GENERATE PREDICTION
    # ======================================

    def predict(self, model, features):

        classes = list(
            getattr(model, "classes_", [])
        )

        if len(classes) != 2 or set(classes) != {0, 1}:

            raise ValueError(
                "Expected binary model classes 0 and 1."
            )

        probabilities = np.asarray(
            model.predict_proba(features),
            dtype=float,
        )

        if probabilities.shape != (1, 2):

            raise ValueError(
                "Invalid probability output shape."
            )

        if (
            not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or (probabilities > 1).any()
            or not math.isclose(
                float(probabilities.sum()),
                1.0,
                abs_tol=1e-6,
            )
        ):

            raise ValueError(
                "Invalid model probabilities."
            )

        up_probability = float(
            probabilities[0, classes.index(1)]
        )

        non_up_probability = float(
            probabilities[0, classes.index(0)]
        )

        predicted_class = int(
            up_probability >= 0.5
        )

        return {

            "predicted_class": predicted_class,

            "direction": (
                "UP"
                if predicted_class == 1
                else "NON_UP"
            ),

            "up_probability_pct": round(
                up_probability * 100, 4
            ),

            "non_up_probability_pct": round(
                non_up_probability * 100, 4
            ),

            "decision_threshold": 0.5,

            "prediction_horizon_sessions": 5,

            "probability_calibration_verified": False,
        }

    # ======================================
    # SHAP EXPLAINABILITY
    # ======================================

    def explain_prediction(self, model, features):

        if not self.enable_shap:

            return {
                "status": "disabled",
                "feature_contributions": [],
            }

        try:

            import shap

            explainer = shap.TreeExplainer(model)

            values = explainer.shap_values(features)

            if isinstance(values, list):

                classes = list(model.classes_)

                contributions = np.asarray(
                    values[classes.index(1)]
                )[0]

            else:

                values = np.asarray(values)

                if values.ndim == 3:

                    classes = list(model.classes_)

                    contributions = values[
                        0, :, classes.index(1)
                    ]

                else:

                    # Do not assume the output class
                    # or scale for ambiguous SHAP arrays.

                    raise ValueError(
                        "SHAP output semantics require "
                        "model-specific verification."
                    )

            if len(contributions) != len(features.columns):

                raise ValueError(
                    "SHAP feature count mismatch."
                )

            if not np.isfinite(contributions).all():

                raise ValueError(
                    "Invalid SHAP contributions."
                )

            ranked = sorted(

                zip(
                    features.columns,
                    contributions,
                ),

                key=lambda item: abs(item[1]),

                reverse=True,
            )

            return {

                "status": "available",

                "explained_class": 1,

                "output_scale": (
                    "Model-specific SHAP output"
                ),

                "feature_contributions": [

                    {
                        "feature": str(name),
                        "shap_value": round(
                            float(value), 8
                        ),
                    }

                    for name, value in ranked[:10]
                ],
            }

        except Exception as exc:

            logger.warning(
                "SHAP explanation unavailable: %s",
                exc,
            )

            return {

                "status": "unavailable",

                "reason": str(exc),

                "feature_contributions": [],
            }

    # ======================================
    # MAIN AGENT EXECUTION
    # ======================================

    def execute(self, state: AgentState):

        model = self.load_model()

        features, analysis_date, data = (
            self.prepare_features(state, model)
        )

        prediction = self.predict(
            model, features
        )

        explanation = self.explain_prediction(
            model, features
        )

        warnings = list(
            data.get("warnings", [])
        )

        warnings.extend([

            "Model probabilities are not verified "
            "probabilities of future investment returns.",

            "Historical model performance does not "
            "guarantee future predictive performance.",

            "The original feature engineering and "
            "target definition must be independently "
            "verified before deployment.",

            "Previously evaluated test data is "
            "not an untouched holdout.",

            "Latest market bar finality is unverified.",
        ])

        auc = self.metadata.get("holdout_roc_auc")

        if isinstance(auc, (int, float)) and auc <= 0.5:

            warnings.append(
                "Reported holdout ROC-AUC is at or "
                "below the random-ranking baseline."
            )

        return {

            "ticker": state.ticker,

            "analysis_date": analysis_date,

            "model_name": type(model).__name__,

            "model_artifact": self.model_path.name,

            "target": "Target_5D",

            "feature_count": len(features.columns),

            "feature_names": list(features.columns),

            "prediction": prediction,

            "model_metadata": self.metadata,

            "explainability": explanation,

            "data_source": data.get("actual_source"),

            "warnings": warnings,

            "research_only": True,

            "live_trading_approved": False,
        }
