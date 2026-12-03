
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

from xgboost import XGBClassifier

from tune_hyperparameters import (
    load_training_data,
    create_cv_splits,
)


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/modeling"
REPORT_DIR = ROOT / "data/reports/modeling"
MODEL_DIR = ROOT / "data/processed/models"

TEST_PATH = DATA_DIR / "test_dataset.csv"

PARAMS_PATH = (
    REPORT_DIR / "hyperparameter_best_params.json"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Target_5D"
RANDOM_STATE = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    X_train, y_train, dates, features = (
        load_training_data()
    )

    test = pd.read_csv(TEST_PATH)

    test["Date"] = pd.to_datetime(
        test["Date"], errors="raise"
    )

    test = (
        test.dropna(subset=[TARGET])
        .sort_values(["Date", "Ticker"])
        .reset_index(drop=True)
    )

    missing = set(features) - set(test.columns)

    if missing:
        raise ValueError(
            f"Missing test features: {missing}"
        )

    if dates.max() >= test["Date"].min():
        raise ValueError(
            "Training and test dates overlap."
        )

    X_test = test[features].replace(
        [np.inf, -np.inf], np.nan
    )

    if set(test[TARGET].unique()) != {0, 1}:
        raise ValueError(
            "Test dataset must contain both classes."
        )

    y_test = test[TARGET].astype(int)

    logger.info("Training rows: %s", len(X_train))
    logger.info("Testing rows: %s", len(X_test))
    logger.info("Total features: %s", len(features))

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        dates,
        features,
        test,
    )


# ==========================================
# BUILD CANDIDATE MODELS
# ==========================================

def build_models():

    if not PARAMS_PATH.exists():
        raise FileNotFoundError(
            "Complete Phase C9 hyperparameter tuning first."
        )

    with open(PARAMS_PATH) as file:
        tuning = json.load(file)

    results = tuning["results"]

    logistic = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "model",
            LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    random_forest = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "model",
            RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        ),
    ])

    xgboost = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "model",
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        ),
    ])

    random_forest.set_params(
        **results["Random Forest"]["best_params"]
    )

    xgboost.set_params(
        **results["XGBoost"]["best_params"]
    )

    return {
        "Logistic Regression": logistic,
        "Random Forest": random_forest,
        "XGBoost": xgboost,
    }


# ==========================================
# SELECT BEST MODEL
# ==========================================

def select_best_model(X, y, dates, models):

    cv_splits = create_cv_splits(dates, y)

    results = []

    for name, model in models.items():

        logger.info("Evaluating %s", name)

        scores = cross_val_score(
            model,
            X,
            y,
            cv=cv_splits,
            scoring="roc_auc",
            n_jobs=2,
            error_score="raise",
        )

        results.append({
            "model": name,
            "cv_roc_auc_mean": float(scores.mean()),
            "cv_roc_auc_std": float(scores.std()),
        })

    comparison = (
        pd.DataFrame(results)
        .sort_values(
            "cv_roc_auc_mean",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    comparison.to_csv(
        REPORT_DIR / "final_model_selection.csv",
        index=False,
    )

    print("\nFINAL MODEL COMPARISON")
    print("=" * 65)
    print(comparison.to_string(index=False))

    best_name = comparison.iloc[0]["model"]

    logger.info("Selected model: %s", best_name)

    return best_name, models[best_name], comparison


# ==========================================
# FINAL MODEL EVALUATION
# ==========================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_test, predictions, zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_test, predictions, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
    }

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        REPORT_DIR / "final_classification_report.csv"
    )

    print("\nFINAL TEST METRICS")
    print("=" * 65)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    return metrics, predictions, probabilities


# ==========================================
# GENERATE VISUALIZATIONS
# ==========================================

def generate_charts(y_test, predictions, probabilities):

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        cmap="Blues",
    )

    plt.title("Final Model - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "final_confusion_matrix.png",
        dpi=200,
    )

    plt.close()

    RocCurveDisplay.from_predictions(
        y_test,
        probabilities,
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
    )

    plt.title("Final Model - ROC Curve")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "final_roc_curve.png",
        dpi=200,
    )

    plt.close()


# ==========================================
# SAVE FINAL MODEL AND REPORTS
# ==========================================

def save_outputs(
    model,
    model_name,
    metrics,
    features,
    test,
    predictions,
    probabilities,
    comparison,
):

    joblib.dump(
        model,
        MODEL_DIR / "final_model.joblib",
    )

    metadata = {
        "selected_model": model_name,
        "target": TARGET,
        "prediction_horizon": "5 trading days",
        "feature_columns": features,
        "feature_count": len(features),
        "selection_cv_roc_auc": float(
            comparison.iloc[0]["cv_roc_auc_mean"]
        ),
        "test_metrics": metrics,
        "classification_threshold": 0.5,
        "test_previously_evaluated": True,
    }

    with open(
        REPORT_DIR / "final_model_metrics.json",
        "w",
    ) as file:
        json.dump(metadata, file, indent=4)

    output = test[["Date", "Ticker"]].copy()

    output["Actual"] = test[TARGET].astype(int)
    output["Predicted"] = predictions
    output["Probability_Up"] = probabilities
    output["Probability_Down"] = 1 - probabilities

    output.to_csv(
        REPORT_DIR / "final_model_predictions.csv",
        index=False,
    )

    logger.info("Final model saved successfully.")


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    logger.info("PHASE C10 STARTED")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        dates,
        features,
        test,
    ) = load_data()

    models = build_models()

    best_name, best_model, comparison = (
        select_best_model(
            X_train,
            y_train,
            dates,
            models,
        )
    )

    logger.info("Training final model...")

    best_model.fit(X_train, y_train)

    metrics, predictions, probabilities = (
        evaluate_model(
            best_model,
            X_test,
            y_test,
        )
    )

    generate_charts(
        y_test,
        predictions,
        probabilities,
    )

    save_outputs(
        best_model,
        best_name,
        metrics,
        features,
        test,
        predictions,
        probabilities,
        comparison,
    )

    if metrics["roc_auc"] <= 0.5:
        logger.warning(
            "Test ROC-AUC is at or below random ranking."
        )

    logger.info("PHASE C10 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
