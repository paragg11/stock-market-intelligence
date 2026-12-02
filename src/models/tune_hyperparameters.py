
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    RandomizedSearchCV,
    TimeSeriesSplit,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = (
    ROOT / "data/processed/modeling/train_dataset.csv"
)

REPORT_DIR = ROOT / "data/reports/modeling"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Target_5D"

RANDOM_STATE = 42
N_SPLITS = 3
GAP = 5
N_ITER = 12

EXCLUDE_COLUMNS = [
    "Date",
    "Ticker",
    "Future_Close_5D",
    "Forward_Return_5D",
    "Target_5D",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ==========================================
# LOAD TRAINING DATA
# ==========================================

def load_training_data():

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(TRAIN_PATH)

    df = pd.read_csv(TRAIN_PATH)

    df["Date"] = pd.to_datetime(
        df["Date"], errors="raise"
    )

    df = (
        df.dropna(subset=[TARGET])
        .sort_values(["Date", "Ticker"])
        .reset_index(drop=True)
    )

    feature_columns = [
        col
        for col in df.select_dtypes(
            include=np.number
        ).columns
        if col not in EXCLUDE_COLUMNS
    ]

    if not feature_columns:
        raise ValueError("No numeric features found.")

    X = df[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError("Expected binary target: 0 and 1.")

    y = df[TARGET].astype(int)

    dates = df["Date"]

    logger.info("Training rows: %s", len(X))
    logger.info("Total features: %s", len(feature_columns))
    logger.info("Target distribution:\n%s", y.value_counts())

    return X, y, dates, feature_columns


# ==========================================
# PURGED TIME-SERIES CROSS-VALIDATION
# ==========================================

def create_cv_splits(dates, y):

    unique_dates = np.array(
        sorted(dates.unique())
    )

    splitter = TimeSeriesSplit(
        n_splits=N_SPLITS,
        gap=GAP,
    )

    splits = []

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(unique_dates), start=1
    ):

        train_dates = unique_dates[train_idx]
        val_dates = unique_dates[val_idx]

        train_rows = np.flatnonzero(
            dates.isin(train_dates).to_numpy()
        )

        val_rows = np.flatnonzero(
            dates.isin(val_dates).to_numpy()
        )

        if (
            y.iloc[train_rows].nunique() != 2
            or y.iloc[val_rows].nunique() != 2
        ):
            raise ValueError(
                f"Fold {fold} does not contain both classes."
            )

        splits.append((train_rows, val_rows))

        logger.info(
            "Fold %s | Train: %s | Validation: %s",
            fold,
            len(train_rows),
            len(val_rows),
        )

    return splits


# ==========================================
# RANDOM FOREST TUNING
# ==========================================

def tune_random_forest(X, y, cv_splits):

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "model",
            RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        ),
    ])

    params = {
        "model__n_estimators": [100, 200, 300, 500],
        "model__max_depth": [3, 5, 8, 12, None],
        "model__min_samples_split": [2, 5, 10, 20],
        "model__min_samples_leaf": [1, 2, 5, 10],
        "model__max_features": ["sqrt", "log2", 0.5],
        "model__class_weight": [None, "balanced"],
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=params,
        n_iter=N_ITER,
        scoring="roc_auc",
        cv=cv_splits,
        random_state=RANDOM_STATE,
        n_jobs=2,
        verbose=2,
        refit=True,
        error_score="raise",
    )

    search.fit(X, y)

    return search


# ==========================================
# XGBOOST TUNING
# ==========================================

def tune_xgboost(X, y, cv_splits):

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "model",
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                tree_method="hist",
                n_jobs=1,
            ),
        ),
    ])

    params = {
        "model__n_estimators": [100, 200, 300, 500],
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__min_child_weight": [1, 3, 5],
        "model__reg_lambda": [1, 5, 10],
        "model__reg_alpha": [0, 0.1, 1],
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=params,
        n_iter=N_ITER,
        scoring="roc_auc",
        cv=cv_splits,
        random_state=RANDOM_STATE,
        n_jobs=2,
        verbose=2,
        refit=True,
        error_score="raise",
    )

    search.fit(X, y)

    return search


# ==========================================
# SAVE RESULTS
# ==========================================

def save_results(results, feature_columns):

    comparison = []
    best_params = {}

    for name, search in results.items():

        filename = name.lower().replace(" ", "_")

        pd.DataFrame(search.cv_results_).to_csv(
            REPORT_DIR / f"{filename}_tuning_results.csv",
            index=False,
        )

        comparison.append({
            "model": name,
            "best_cv_roc_auc": float(search.best_score_),
            "cv_std": float(
                search.cv_results_["std_test_score"][
                    search.best_index_
                ]
            ),
        })

        best_params[name] = {
            "best_score": float(search.best_score_),
            "best_params": search.best_params_,
        }

    comparison_df = (
        pd.DataFrame(comparison)
        .sort_values("best_cv_roc_auc", ascending=False)
        .reset_index(drop=True)
    )

    comparison_df.to_csv(
        REPORT_DIR / "hyperparameter_comparison.csv",
        index=False,
    )

    metadata = {
        "method": "RandomizedSearchCV",
        "scoring": "roc_auc",
        "n_splits": N_SPLITS,
        "gap": GAP,
        "n_iter": N_ITER,
        "preprocessing": "Fold-level median imputation",
        "feature_columns": feature_columns,
        "results": best_params,
    }

    with open(
        REPORT_DIR / "hyperparameter_best_params.json",
        "w",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\nHYPERPARAMETER TUNING RESULTS")
    print("=" * 60)
    print(comparison_df.to_string(index=False))

    print("\nBest tuned model:")
    print(comparison_df.iloc[0]["model"])


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    logger.info("PHASE C9 STARTED")

    X, y, dates, feature_columns = load_training_data()

    cv_splits = create_cv_splits(dates, y)

    results = {}

    logger.info("Tuning Random Forest...")

    results["Random Forest"] = tune_random_forest(
        X, y, cv_splits
    )

    logger.info("Tuning XGBoost...")

    results["XGBoost"] = tune_xgboost(
        X, y, cv_splits
    )

    save_results(results, feature_columns)

    logger.info("PHASE C9 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
