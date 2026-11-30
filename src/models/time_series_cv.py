
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from xgboost import XGBClassifier


# ============================================================
# CONFIGURATION
# ============================================================

logging.basicConfig(level=logging.INFO)

DATA_DIR = Path("data/processed/modeling")
REPORT_DIR = Path("data/reports/modeling")

TRAIN_FILE = DATA_DIR / "train_dataset.csv"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Target_5D"

N_SPLITS = 3
PURGE_DAYS = 5

RANDOM_STATE = 42

EXCLUDED_COLUMNS = [
    "Date",
    "Ticker",
    "Target_5D",
    "Forward_Return_5D",
    "Future_Close_5D"
]


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_data():

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_FILE}"
        )

    df = pd.read_csv(TRAIN_FILE)

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="raise"
    )

    df["Ticker"] = df["Ticker"].astype(str)

    df = df.sort_values(
        ["Date", "Ticker"]
    ).reset_index(drop=True)

    if df[TARGET].nunique() != 2:
        raise ValueError(
            "Training dataset must contain both target classes."
        )

    return df


# ============================================================
# 2. FEATURE PREPARATION
# ============================================================

def prepare_features(df):

    feature_columns = [
        col
        for col in df.select_dtypes(include="number").columns
        if col not in EXCLUDED_COLUMNS
    ]

    X = df[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    # Remove completely missing columns
    feature_columns = [
        col for col in feature_columns
        if X[col].notna().any()
    ]

    X = X[feature_columns]

    # Remove constant features
    feature_columns = [
        col for col in feature_columns
        if X[col].nunique(dropna=True) > 1
    ]

    X = X[feature_columns]

    if X.empty or len(feature_columns) == 0:
        raise ValueError("No usable numerical features found.")

    y = df[TARGET].astype(int)

    return X, y, feature_columns


# ============================================================
# 3. BUILD MODELS
# ============================================================

def build_models(y_train):

    positive = int((y_train == 1).sum())
    negative = int((y_train == 0).sum())

    if positive == 0 or negative == 0:
        raise ValueError(
            "Both classes must exist in each training fold."
        )

    scale_pos_weight = negative / positive

    logistic_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "model",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            )
        )
    ])

    random_forest_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "model",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                max_features="sqrt",
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    ])

    xgboost_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "model",
            XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=5,
                reg_lambda=2,
                scale_pos_weight=scale_pos_weight,
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    ])

    return {
        "Logistic Regression": logistic_pipeline,
        "Random Forest": random_forest_pipeline,
        "XGBoost": xgboost_pipeline
    }


# ============================================================
# 4. EVALUATION
# ============================================================

def evaluate_model(model, X_valid, y_valid):

    predictions = model.predict(X_valid)

    probabilities = model.predict_proba(X_valid)[:, 1]

    metrics = {
        "accuracy": float(
            accuracy_score(y_valid, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_valid, predictions)
        ),
        "precision": float(
            precision_score(
                y_valid, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_valid, predictions, zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_valid, predictions, zero_division=0
            )
        ),
        "roc_auc": (
            float(
                roc_auc_score(y_valid, probabilities)
            )
            if y_valid.nunique() > 1 else None
        )
    }

    return metrics


# ============================================================
# 5. TIME-SERIES CROSS-VALIDATION
# ============================================================

def run_cross_validation(df, X, y, features):

    unique_dates = np.array(
        sorted(df["Date"].unique())
    )

    if len(unique_dates) <= N_SPLITS + PURGE_DAYS:
        raise ValueError(
            "Not enough unique dates for the requested "
            "cross-validation and purge settings."
        )

    splitter = TimeSeriesSplit(
        n_splits=N_SPLITS,
        gap=PURGE_DAYS
    )

    results = []

    print("\n========== WALK-FORWARD VALIDATION ==========")

    print("Unique trading dates:", len(unique_dates))
    print("Number of folds:", N_SPLITS)
    print("Purge days:", PURGE_DAYS)
    print("Features:", len(features))

    for fold_number, (train_idx, valid_idx) in enumerate(
        splitter.split(unique_dates),
        start=1
    ):

        train_dates = unique_dates[train_idx]
        valid_dates = unique_dates[valid_idx]

        train_mask = df["Date"].isin(train_dates)
        valid_mask = df["Date"].isin(valid_dates)

        X_train = X.loc[train_mask]
        X_valid = X.loc[valid_mask]

        y_train = y.loc[train_mask]
        y_valid = y.loc[valid_mask]

        print(f"\n========== FOLD {fold_number} ==========")

        print("Training rows:", len(X_train))
        print("Validation rows:", len(X_valid))

        print(
            "Training period:",
            df.loc[train_mask, "Date"].min().date(),
            "to",
            df.loc[train_mask, "Date"].max().date()
        )

        print(
            "Validation period:",
            df.loc[valid_mask, "Date"].min().date(),
            "to",
            df.loc[valid_mask, "Date"].max().date()
        )

        if y_train.nunique() < 2:
            raise ValueError(
                f"Fold {fold_number}: training has only one class."
            )

        if y_valid.nunique() < 2:
            logging.warning(
                "Fold %s validation has only one class; "
                "ROC-AUC will be unavailable.",
                fold_number
            )

        # Confirm temporal separation
        assert (
            df.loc[train_mask, "Date"].max()
            < df.loc[valid_mask, "Date"].min()
        )

        models = build_models(y_train)

        for model_name, model in models.items():

            print(f"\nTraining {model_name}...")

            model.fit(X_train, y_train)

            metrics = evaluate_model(
                model,
                X_valid,
                y_valid
            )

            row = {
                "fold": fold_number,
                "model": model_name,
                "train_rows": len(X_train),
                "validation_rows": len(X_valid),
                "train_end": str(
                    df.loc[train_mask, "Date"].max().date()
                ),
                "validation_start": str(
                    df.loc[valid_mask, "Date"].min().date()
                ),
                "validation_end": str(
                    df.loc[valid_mask, "Date"].max().date()
                ),
                **metrics
            }

            results.append(row)

            print(
                "Accuracy:",
                round(metrics["accuracy"], 4)
            )

            print(
                "ROC-AUC:",
                metrics["roc_auc"]
            )

    return pd.DataFrame(results)


# ============================================================
# 6. CREATE SUMMARY
# ============================================================

def create_summary(results):

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc"
    ]

    summary = (
        results.groupby("model")[metric_columns]
        .agg(["mean", "std"])
        .round(4)
    )

    return summary


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("\n======================================")
    print(" STOCK MARKET TIME-SERIES VALIDATION")
    print("======================================")

    df = load_data()

    print("\nDataset shape:", df.shape)
    print("Stocks:", df["Ticker"].nunique())

    X, y, features = prepare_features(df)

    results = run_cross_validation(
        df,
        X,
        y,
        features
    )

    summary = create_summary(results)

    # Save fold-level results
    results_file = (
        REPORT_DIR / "time_series_cv_results.csv"
    )

    results.to_csv(
        results_file,
        index=False
    )

    # Save summary
    summary_file = (
        REPORT_DIR / "time_series_cv_summary.csv"
    )

    summary.to_csv(summary_file)

    # Save metadata
    metadata = {
        "validation_method": "Expanding window TimeSeriesSplit",
        "n_splits": N_SPLITS,
        "purge_days": PURGE_DAYS,
        "feature_count": len(features),
        "stocks": sorted(df["Ticker"].unique().tolist()),
        "training_rows": len(df),
        "validation_models": [
            "Logistic Regression",
            "Random Forest",
            "XGBoost"
        ],
        "test_dataset_used": False
    }

    metadata_file = (
        REPORT_DIR / "time_series_cv_metadata.json"
    )

    with open(metadata_file, "w") as file:
        json.dump(metadata, file, indent=4)

    print("\n========== FOLD RESULTS ==========")

    print(
        results[
            ["fold", "model", "accuracy", "f1_score", "roc_auc"]
        ].to_string(index=False)
    )

    print("\n========== AVERAGE MODEL PERFORMANCE ==========")

    print(summary)

    print("\nSaved fold results:", results_file)
    print("Saved summary:", summary_file)
    print("Saved metadata:", metadata_file)

    print("\nTIME-SERIES CROSS-VALIDATION COMPLETED")


if __name__ == "__main__":
    main()
