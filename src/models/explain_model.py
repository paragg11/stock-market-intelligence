
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT / "data/processed/models/final_model.joblib"
)

METADATA_PATH = (
    ROOT / "data/reports/modeling/final_model_metrics.json"
)

TRAIN_PATH = (
    ROOT / "data/processed/modeling/train_dataset.csv"
)

TEST_PATH = (
    ROOT / "data/processed/modeling/test_dataset.csv"
)

REPORT_DIR = (
    ROOT / "data/reports/explainability"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
BACKGROUND_SIZE = 50
EXPLANATION_SIZE = 100

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ==========================================
# LOAD MODEL AND METADATA
# ==========================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Complete Phase C10 before running SHAP."
        )

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH) as file:
        metadata = json.load(file)

    features = metadata["feature_columns"]

    logger.info(
        "Selected model: %s",
        metadata["selected_model"],
    )

    logger.info(
        "Total features: %s",
        len(features),
    )

    return model, metadata, features


# ==========================================
# LOAD EXPLANATION DATA
# ==========================================

def load_data(features):

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    for name, frame in [
        ("Training", train),
        ("Testing", test),
    ]:

        missing = set(features) - set(frame.columns)

        if missing:
            raise ValueError(
                f"{name} dataset missing features: {missing}"
            )

    train_features = train[features].replace(
        [np.inf, -np.inf], np.nan
    )

    test_features = test[features].replace(
        [np.inf, -np.inf], np.nan
    )

    background = train_features.sample(
        n=min(BACKGROUND_SIZE, len(train_features)),
        random_state=RANDOM_STATE,
    )

    sample = test_features.sample(
        n=min(EXPLANATION_SIZE, len(test_features)),
        random_state=RANDOM_STATE,
    )

    # Include at least one observation per ticker.
    if "Ticker" in test.columns:

        latest_rows = (
            test.assign(
                Date=pd.to_datetime(test["Date"])
            )
            .sort_values("Date")
            .groupby("Ticker")
            .tail(1)
            .index
        )

        sample = pd.concat([
            sample,
            test_features.loc[latest_rows],
        ])

        sample = sample.loc[
            ~sample.index.duplicated()
        ]

    sample_metadata = test.loc[
        sample.index, ["Date", "Ticker"]
    ].reset_index(drop=True)

    logger.info(
        "Background observations: %s",
        len(background),
    )

    logger.info(
        "Explanation observations: %s",
        len(sample),
    )

    return (
        background,
        sample.reset_index(drop=True),
        sample_metadata,
    )


# ==========================================
# CREATE SHAP EXPLAINER
# ==========================================

def calculate_shap(
    model,
    background,
    sample,
    features,
):

    # Explain the complete trained pipeline,
    # including its preprocessing steps.

    def predict_up_probability(values):

        frame = pd.DataFrame(
            values,
            columns=features,
        )

        probabilities = model.predict_proba(frame)

        positive_index = list(model.classes_).index(1)

        return probabilities[:, positive_index]

    logger.info("Creating SHAP explainer...")

    explainer = shap.Explainer(
        predict_up_probability,
        background,
        algorithm="permutation",
        seed=RANDOM_STATE,
    )

    logger.info("Calculating SHAP values...")

    shap_values = explainer(
        sample,
        max_evals=2 * len(features) + 1,
    )

    probabilities = predict_up_probability(sample)

    reconstructed = (
        np.asarray(shap_values.base_values).reshape(-1)
        + shap_values.values.sum(axis=1)
    )

    if not np.allclose(
        reconstructed,
        probabilities,
        atol=1e-5,
    ):
        raise ValueError(
            "SHAP additivity validation failed."
        )

    logger.info("SHAP additivity validation passed.")

    return shap_values, probabilities


# ==========================================
# GLOBAL FEATURE IMPORTANCE
# ==========================================

def save_feature_importance(
    shap_values,
    features,
):

    importance = pd.DataFrame({
        "feature": features,
        "mean_absolute_shap": np.abs(
            shap_values.values
        ).mean(axis=0),
        "mean_shap": shap_values.values.mean(axis=0),
    })

    importance = importance.sort_values(
        "mean_absolute_shap",
        ascending=False,
    ).reset_index(drop=True)

    importance.to_csv(
        REPORT_DIR / "shap_feature_importance.csv",
        index=False,
    )

    print("\nTOP 15 IMPORTANT FEATURES")
    print("=" * 65)

    print(
        importance.head(15).to_string(index=False)
    )

    return importance


# ==========================================
# GENERATE SHAP VISUALIZATIONS
# ==========================================

def generate_plots(shap_values):

    logger.info("Generating SHAP bar plot...")

    shap.plots.bar(
        shap_values,
        max_display=15,
        show=False,
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "shap_feature_importance.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close("all")

    logger.info("Generating SHAP beeswarm plot...")

    shap.plots.beeswarm(
        shap_values,
        max_display=15,
        show=False,
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "shap_beeswarm.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close("all")

    logger.info("Generating SHAP waterfall plot...")

    shap.plots.waterfall(
        shap_values[0],
        max_display=12,
        show=False,
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "shap_waterfall.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close("all")


# ==========================================
# INDIVIDUAL PREDICTION EXPLANATIONS
# ==========================================

def generate_stock_explanations(
    shap_values,
    sample,
    sample_metadata,
    probabilities,
    features,
):

    explanations = []

    for ticker in sample_metadata["Ticker"].unique():

        ticker_rows = sample_metadata.index[
            sample_metadata["Ticker"] == ticker
        ]

        dates = pd.to_datetime(
            sample_metadata.loc[ticker_rows, "Date"]
        )

        row_index = dates.idxmax()

        contributions = shap_values.values[row_index]

        feature_details = []

        for feature_index, feature in enumerate(features):

            contribution = float(
                contributions[feature_index]
            )

            value = sample.iloc[
                row_index, feature_index
            ]

            feature_details.append({
                "feature": feature,
                "feature_value": (
                    None if pd.isna(value)
                    else float(value)
                ),
                "shap_value": contribution,
                "impact": (
                    "Positive" if contribution > 0
                    else "Negative" if contribution < 0
                    else "Neutral"
                ),
            })

        feature_details.sort(
            key=lambda item: abs(item["shap_value"]),
            reverse=True,
        )

        probability = float(
            probabilities[row_index]
        )

        explanation = {
            "ticker": str(ticker),
            "date": str(
                sample_metadata.loc[row_index, "Date"]
            ),
            "prediction": (
                "UP" if probability >= 0.5
                else "DOWN"
            ),
            "probability_up": probability,
            "probability_down": 1 - probability,
            "base_probability": float(
                np.asarray(
                    shap_values.base_values[row_index]
                ).item()
            ),
            "top_positive_features": [
                item for item in feature_details
                if item["shap_value"] > 0
            ][:5],
            "top_negative_features": [
                item for item in feature_details
                if item["shap_value"] < 0
            ][:5],
        }

        explanations.append(explanation)

    with open(
        REPORT_DIR / "stock_explanations.json",
        "w",
    ) as file:

        json.dump(
            explanations,
            file,
            indent=4,
            allow_nan=False,
        )

    return explanations


# ==========================================
# SAVE EXPLAINABILITY REPORT
# ==========================================

def save_report(
    metadata,
    importance,
    explanations,
    sample,
):

    report = {
        "model": metadata["selected_model"],
        "method": "SHAP Permutation Explainer",
        "output_space": "Upward class probability",
        "prediction_horizon": "5 trading days",
        "observations_explained": len(sample),
        "stocks_explained": len(explanations),
        "top_10_features": (
            importance.head(10).to_dict(
                orient="records"
            )
        ),
        "additivity_validated": True,
        "data_source": "Historical test dataset",
        "limitations": [
            "SHAP explains model behavior, not causality.",
            "Feature importance depends on background data.",
            "Historical predictions are not live signals.",
            "Model explanations do not establish profitability.",
        ],
    }

    with open(
        REPORT_DIR / "explainability_report.json",
        "w",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    logger.info(
        "Explainability report saved successfully."
    )


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    logger.info("PHASE C11 STARTED")

    model, metadata, features = load_model()

    background, sample, sample_metadata = (
        load_data(features)
    )

    shap_values, probabilities = calculate_shap(
        model,
        background,
        sample,
        features,
    )

    importance = save_feature_importance(
        shap_values,
        features,
    )

    generate_plots(shap_values)

    explanations = generate_stock_explanations(
        shap_values,
        sample,
        sample_metadata,
        probabilities,
        features,
    )

    save_report(
        metadata,
        importance,
        explanations,
        sample,
    )

    print("\nSHAP EXPLAINABILITY COMPLETED")
    print("=" * 65)

    print(
        "Model:", metadata["selected_model"]
    )

    print(
        "Stocks explained:", len(explanations)
    )

    print(
        "Most important feature:",
        importance.iloc[0]["feature"],
    )

    print("Reports saved to:", REPORT_DIR)

    logger.info(
        "PHASE C11 COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
