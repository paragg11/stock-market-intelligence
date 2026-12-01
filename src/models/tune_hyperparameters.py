
"""
Phase C9: Hyperparameter Optimization

Tunes Random Forest and XGBoost using chronological,
purged, expanding-window cross-validation.

The final test dataset is never accessed.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from xgboost import XGBClassifier


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

TRAIN_FILE = (
    ROOT_DIR / "data/processed/modeling/train_dataset.csv"
)

REPORT_DIR = ROOT_DIR / "data/reports/modeling"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 3
GAP = 5
N_ITER = 12

TARGET = "Target_5D"

EXCLUDED_COLUMNS = [
    "Date",
    "Ticker",
    "Target_5D",
    "Forward_Return_5D",
    "Future_Close_5D",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# LOAD AND PREPARE TRAINING DATA
# --------------------------------------------------

def load_training_data():

    logger.info("Loading training dataset...")

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_FILE}"
        )

    df = pd.read_csv(TRAIN_FILE)

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values(
        ["Date", "Ticker"]
    ).reset_index(drop=True)

    feature_columns = [
        col for col in df.select_dtypes(include=[np.number]).columns
        if col not in EXCLUDED_COLUMNS
    ]

    X = df[feature_columns].copy()
    y = df[TARGET].copy()

    X = X.replace([np.inf, -np.inf], np.nan)

    X = X.dropna(axis=1, how="all")

    feature_columns = X.columns.tolist()

    # Remove constant features
    constant_columns = [
        col for col in X.columns
        if X[col].nunique(dropna=True) <= 1
    ]

    X.drop(columns=constant_columns, inplace=True)

    feature_columns = X.columns.tolist()

    # Median imputation learned from training data only.
    medians = X.median()

    X = X.fillna(medians)

    valid_rows = y.notna()

    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].astype(int).reset_index(drop=True)

    dates = df.loc[valid_rows, "Date"].reset_index(drop=True)

    logger.info("Training rows: %s", len(X))
    logger.info("Features: %s", len(feature_columns))
    logger.info("Target distribution:\n%s", y.value_counts())

    if y.nunique() != 2:
        raise ValueError("Target must contain two classes.")

    return X, y, dates, feature_columns


# --------------------------------------------------
# CREATE DATE-LEVEL PURGED CV SPLITS
# --------------------------------------------------

def create_cv_splits(dates):

    logger.info("Creating purged time-series folds...")

    unique_dates = np.array(sorted(dates.unique()))

    splitter = TimeSeriesSplit(
        n_splits=N_SPLITS,
        gap=GAP,
    )

    splits = []

    for fold, (train_dates_idx, val_dates_idx) in enumerate(
        splitter.split(unique_dates), start=1
    ):

        train_dates = unique_dates[train_dates_idx]
        val_dates = unique_dates[val_dates_idx]

        train_idx = np.flatnonzero(
            dates.isin(train_dates).to_numpy()
        )

        val_idx = np.flatnonzero(
            dates.isin(val_dates).to_numpy()
        )

        splits.append((train_idx, val_idx))

        logger.info(
            "Fold %s | Train: %s to %s | Validation: %s to %s",
            fold,
            train_dates[0],
            train_dates[-1],
            val_dates[0],
            val_dates[-1],
        )

    return splits


# --------------------------------------------------
# RANDOM FOREST HYPERPARAMETER SEARCH
# --------------------------------------------------

def tune_random_forest(X, y, cv_splits):

    logger.info("Starting Random Forest optimization...")

    model = RandomForestClassifier(
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )

    param_distributions = {
        "n_estimators": [200, 300, 400, 500],
        "max_depth": [5, 8, 10, 12, 15, None],
        "min_samples_split": [5, 10, 15, 20],
        "min_samples_leaf": [2, 4, 5, 8],
        "max_features": ["sqrt", "log2"],
        "criterion": ["gini", "entropy"],
    }

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=N_ITER,
        scoring="roc_auc",
        cv=cv_splits,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=1,
        refit=True,
        error_score="raise",
    )

    search.fit(X, y)

    logger.info(
        "Random Forest best ROC-AUC: %.4f",
        search.best_score_,
    )

    return search


# --------------------------------------------------
# XGBOOST HYPERPARAMETER SEARCH
# --------------------------------------------------

def tune_xgboost(X, y, cv_splits):

    logger.info("Starting XGBoost optimization...")

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbosity=0,
    )

    param_distributions = {
        "n_estimators": [200, 300, 400, 500],
        "max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5, 7],
        "reg_lambda": [1, 2, 5, 10],
        "reg_alpha": [0, 0.01, 0.1, 1],
    }

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=N_ITER,
        scoring="roc_auc",
        cv=cv_splits,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=1,
        refit=True,
        error_score="raise",
    )

    search.fit(X, y)

    logger.info(
        "XGBoost best ROC-AUC: %.4f",
        search.best_score_,
    )

    return search


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

def save_results(search_results, feature_columns):

    rows = []
    detailed_results = {}

    for model_name, search in search_results.items():

        rows.append({
            "Model": model_name,
            "Best_CV_ROC_AUC": search.best_score_,
            "CV_Std": search.cv_results_[
                "std_test_score"
            ][search.best_index_],
            "Best_Parameters": json.dumps(
                search.best_params_,
                default=str,
            ),
        })

        detailed_results[model_name] = {
            "best_score": float(search.best_score_),
            "best_parameters": search.best_params_,
        }

        results_df = pd.DataFrame(search.cv_results_)

        results_df = results_df.sort_values(
            "rank_test_score"
        )

        results_df.to_csv(
            REPORT_DIR / f"{model_name.lower()}_tuning_results.csv",
            index=False,
        )

    comparison = pd.DataFrame(rows).sort_values(
        "Best_CV_ROC_AUC",
        ascending=False,
    )

    comparison.to_csv(
        REPORT_DIR / "hyperparameter_comparison.csv",
        index=False,
    )

    metadata = {
        "phase": "C9",
        "method": "RandomizedSearchCV",
        "scoring": "ROC-AUC",
        "cv_strategy": "Date-level expanding-window TimeSeriesSplit",
        "n_splits": N_SPLITS,
        "gap_trading_dates": GAP,
        "iterations_per_model": N_ITER,
        "features": feature_columns,
        "models": detailed_results,
    }

    with open(
        REPORT_DIR / "hyperparameter_best_params.json",
        "w",
    ) as file:

        json.dump(metadata, file, indent=4, default=str)

    logger.info("Optimization reports saved.")

    print("\nHYPERPARAMETER OPTIMIZATION RESULTS")
    print("=" * 60)
    print(comparison.to_string(index=False))
    print("=" * 60)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    logger.info("PHASE C9 STARTED")

    X, y, dates, feature_columns = load_training_data()

    cv_splits = create_cv_splits(dates)

    search_results = {}

    search_results["Random Forest"] = tune_random_forest(
        X, y, cv_splits
    )

    search_results["XGBoost"] = tune_xgboost(
        X, y, cv_splits
    )

    save_results(search_results, feature_columns)

    logger.info("PHASE C9 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
