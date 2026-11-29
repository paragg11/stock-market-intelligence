
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data/processed/modeling")
REPORT_DIR = Path("data/reports/modeling")

TRAIN_FILE = DATA_DIR / "train_dataset.csv"
TEST_FILE = DATA_DIR / "test_dataset.csv"
FULL_FILE = DATA_DIR / "stock_prediction_dataset.csv"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Target_5D"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression_predictions.csv",
    "Random Forest": "random_forest_predictions.csv",
    "XGBoost": "xgboost_predictions.csv"
}


# ============================================================
# 1. LOAD DATASETS
# ============================================================

def load_datasets():

    required_files = [
        TRAIN_FILE,
        TEST_FILE,
        FULL_FILE
    ]

    for file_path in required_files:

        if not file_path.exists():
            raise FileNotFoundError(
                f"Required dataset not found: {file_path}"
            )

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)
    full = pd.read_csv(FULL_FILE)

    for df in [train, test, full]:

        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="raise"
        )

        df["Ticker"] = df["Ticker"].astype(str)

        df[TARGET] = pd.to_numeric(
            df[TARGET],
            errors="raise"
        ).astype(int)

        if not df[TARGET].isin([0, 1]).all():
            raise ValueError(
                "Target must contain only 0 and 1."
            )

    return train, test, full


# ============================================================
# 2. TARGET DISTRIBUTION ANALYSIS
# ============================================================

def check_target_distribution(train, test):

    results = {}

    for name, df in [
        ("train", train),
        ("test", test)
    ]:

        counts = df[TARGET].value_counts()

        results[name] = {
            "total_rows": int(len(df)),
            "class_0": int(counts.get(0, 0)),
            "class_1": int(counts.get(1, 0)),
            "class_0_percentage": float(
                (df[TARGET] == 0).mean() * 100
            ),
            "class_1_percentage": float(
                (df[TARGET] == 1).mean() * 100
            )
        }

    return results


# ============================================================
# 3. TARGET ALIGNMENT VALIDATION
# ============================================================

def check_target_alignment(full):

    required_columns = [
        "Forward_Return_5D",
        TARGET
    ]

    for col in required_columns:

        if col not in full.columns:
            raise ValueError(
                f"Missing target validation column: {col}"
            )

    valid = full["Forward_Return_5D"].notna()

    recalculated_target = (
        full.loc[valid, "Forward_Return_5D"] > 0
    ).astype(int)

    actual_target = full.loc[valid, TARGET].astype(int)

    mismatches = int(
        (actual_target != recalculated_target).sum()
    )

    results = {
        "method": "Forward_Return_5D versus Target_5D",
        "rows_checked": int(valid.sum()),
        "mismatches": mismatches,
        "passed": mismatches == 0
    }

    return results


# ============================================================
# 4. CHRONOLOGICAL SPLIT VALIDATION
# ============================================================

def check_temporal_split(train, test):

    results = {}

    all_tickers = sorted(
        set(train["Ticker"]) | set(test["Ticker"])
    )

    for ticker in all_tickers:

        train_stock = train[
            train["Ticker"] == ticker
        ]

        test_stock = test[
            test["Ticker"] == ticker
        ]

        if train_stock.empty or test_stock.empty:

            results[ticker] = {
                "passed": False,
                "reason": "Missing train or test observations"
            }

            continue

        train_end = train_stock["Date"].max()
        test_start = test_stock["Date"].min()

        results[ticker] = {
            "train_rows": int(len(train_stock)),
            "test_rows": int(len(test_stock)),
            "train_end": str(train_end.date()),
            "test_start": str(test_start.date()),
            "passed": bool(train_end < test_start)
        }

    return results


# ============================================================
# 5. MAJORITY CLASS BASELINE
# ============================================================

def majority_baseline(test):

    y_true = test[TARGET].astype(int)

    majority_class = int(
        y_true.value_counts().idxmax()
    )

    predictions = np.full(
        len(y_true),
        majority_class
    )

    return {
        "majority_class": majority_class,
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                predictions
            )
        )
    }


# ============================================================
# 6. MODEL PREDICTION DIAGNOSTICS
# ============================================================

def check_prediction_file(
    model_name,
    filename,
    test
):

    file_path = REPORT_DIR / filename

    if not file_path.exists():

        return {
            "model": model_name,
            "available": False,
            "reason": f"Missing file: {filename}"
        }

    predictions = pd.read_csv(file_path)

    required_columns = [
        "Date",
        "Ticker",
        TARGET,
        "Predicted_Target",
        "Predicted_Probability_Up"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in predictions.columns
    ]

    if missing_columns:

        return {
            "model": model_name,
            "available": False,
            "reason": f"Missing columns: {missing_columns}"
        }

    predictions["Date"] = pd.to_datetime(
        predictions["Date"],
        errors="raise"
    )

    predictions["Ticker"] = predictions["Ticker"].astype(str)

    # Check duplicate observations
    duplicate_rows = int(
        predictions.duplicated(
            subset=["Ticker", "Date"]
        ).sum()
    )

    # Validate target and prediction values
    y_true = pd.to_numeric(
        predictions[TARGET],
        errors="raise"
    ).astype(int)

    y_pred = pd.to_numeric(
        predictions["Predicted_Target"],
        errors="raise"
    ).astype(int)

    probabilities = pd.to_numeric(
        predictions["Predicted_Probability_Up"],
        errors="raise"
    )

    if not y_pred.isin([0, 1]).all():

        raise ValueError(
            f"Invalid predicted classes in {model_name}"
        )

    if (
        not np.isfinite(probabilities).all()
        or not probabilities.between(0, 1).all()
    ):

        raise ValueError(
            f"Invalid probabilities in {model_name}"
        )

    # Check exact test observation alignment
    test_keys = set(
        zip(test["Ticker"], test["Date"])
    )

    prediction_keys = set(
        zip(predictions["Ticker"], predictions["Date"])
    )

    alignment_passed = (
        test_keys == prediction_keys
        and len(predictions) == len(test)
        and duplicate_rows == 0
    )

    # Check actual target values against test dataset
    expected = test[
        ["Date", "Ticker", TARGET]
    ].copy()

    merged = predictions.merge(
        expected,
        on=["Date", "Ticker"],
        how="outer",
        suffixes=("_prediction", "_test"),
        indicator=True
    )

    target_alignment = (
        (merged["_merge"] == "both").all()
        and (
            merged[f"{TARGET}_prediction"]
            == merged[f"{TARGET}_test"]
        ).all()
    )

    if not alignment_passed or not target_alignment:

        return {
            "model": model_name,
            "available": True,
            "alignment_passed": False,
            "target_alignment_passed": bool(
                target_alignment
            ),
            "passed": False,
            "reason": "Prediction rows do not match test dataset."
        }

    # Overall metrics
    metrics = {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "roc_auc": (
            float(
                roc_auc_score(y_true, probabilities)
            )
            if y_true.nunique() > 1 else None
        ),
        "reversed_probability_roc_auc": (
            float(
                roc_auc_score(
                    y_true,
                    1 - probabilities
                )
            )
            if y_true.nunique() > 1 else None
        ),
        "actual_up_percentage": float(
            y_true.mean() * 100
        ),
        "predicted_up_percentage": float(
            y_pred.mean() * 100
        ),
        "average_up_probability": float(
            probabilities.mean()
        )
    }

    # Individual stock performance
    per_stock = {}

    for ticker, stock in predictions.groupby("Ticker"):

        stock_y = stock[TARGET].astype(int)

        stock_pred = stock[
            "Predicted_Target"
        ].astype(int)

        stock_prob = stock[
            "Predicted_Probability_Up"
        ].astype(float)

        per_stock[ticker] = {
            "rows": int(len(stock)),
            "accuracy": float(
                accuracy_score(
                    stock_y,
                    stock_pred
                )
            ),
            "roc_auc": (
                float(
                    roc_auc_score(
                        stock_y,
                        stock_prob
                    )
                )
                if stock_y.nunique() > 1 else None
            )
        }

    return {
        "model": model_name,
        "available": True,
        "alignment_passed": True,
        "target_alignment_passed": True,
        "passed": True,
        "metrics": metrics,
        "per_stock": per_stock
    }


# ============================================================
# 7. BUILD FINAL DIAGNOSTIC REPORT
# ============================================================

def main():

    print("\n========================================")
    print("     STOCK MARKET MODEL DIAGNOSTICS")
    print("========================================")

    train, test, full = load_datasets()

    print("\nDATASET INFORMATION")

    print("Full dataset:", full.shape)
    print("Training dataset:", train.shape)
    print("Testing dataset:", test.shape)

    # Run diagnostics
    target_results = check_target_distribution(
        train,
        test
    )

    alignment_results = check_target_alignment(
        full
    )

    temporal_results = check_temporal_split(
        train,
        test
    )

    baseline_results = majority_baseline(
        test
    )

    model_results = {}

    for model_name, filename in MODEL_FILES.items():

        result = check_prediction_file(
            model_name,
            filename,
            test
        )

        model_results[model_name] = result

    # Final report
    report = {
        "project": "Stock Market Intelligence",
        "diagnostic_type": "Model Diagnostics",
        "target_distribution": target_results,
        "target_alignment": alignment_results,
        "temporal_split": temporal_results,
        "majority_baseline": baseline_results,
        "models": model_results
    }

    # Save report
    output_file = (
        REPORT_DIR / "model_diagnostics.json"
    )

    with open(output_file, "w") as file:

        json.dump(
            report,
            file,
            indent=4
        )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\n========== TARGET DISTRIBUTION ==========")

    print(
        json.dumps(
            target_results,
            indent=4
        )
    )

    print("\n========== TARGET ALIGNMENT ==========")

    print(
        json.dumps(
            alignment_results,
            indent=4
        )
    )

    print("\n========== TEMPORAL SPLIT ==========")

    print(
        json.dumps(
            temporal_results,
            indent=4
        )
    )

    print("\n========== MAJORITY CLASS BASELINE ==========")

    print(
        json.dumps(
            baseline_results,
            indent=4
        )
    )

    print("\n========== MODEL PERFORMANCE ==========")

    for model_name, result in model_results.items():

        print(f"\nMODEL: {model_name}")

        if not result.get("available"):

            print(
                "Unavailable:",
                result.get("reason")
            )

            continue

        print(
            "Prediction alignment:",
            result.get("alignment_passed")
        )

        print(
            "Target alignment:",
            result.get("target_alignment_passed")
        )

        print(
            json.dumps(
                result.get("metrics", {}),
                indent=4
            )
        )

        print("\nPer-stock performance:")

        print(
            json.dumps(
                result.get("per_stock", {}),
                indent=4
            )
        )

    print("\n========== DIAGNOSTIC SUMMARY ==========")

    print(
        "Target alignment:",
        "PASSED" if alignment_results["passed"]
        else "FAILED"
    )

    print(
        "Temporal split:",
        "PASSED" if all(
            item.get("passed", False)
            for item in temporal_results.values()
        ) else "FAILED"
    )

    for model_name, result in model_results.items():

        print(
            f"{model_name}:",
            "PASSED" if result.get("passed")
            else "FAILED"
        )

    print("\nReport saved:", output_file)

    print("\nMODEL DIAGNOSTICS COMPLETED")


if __name__ == "__main__":
    main()
