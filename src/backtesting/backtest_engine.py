
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_PATH = (
    ROOT / "data/reports/modeling/final_model_predictions.csv"
)

MARKET_DATA_PATH = (
    ROOT / "data/processed/combined_stocks.csv"
)

REPORT_DIR = ROOT / "data/reports/backtesting"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

INITIAL_CAPITAL = 100000

BUY_THRESHOLD = 0.60

HOLDING_PERIOD = 5

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ==========================================
# LOAD HISTORICAL MARKET DATA
# ==========================================

def load_market_data():

    if not MARKET_DATA_PATH.exists():
        raise FileNotFoundError(MARKET_DATA_PATH)

    df = pd.read_csv(MARKET_DATA_PATH)

    required_columns = {
        "Date",
        "Ticker",
        "Open",
        "Close",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing market columns: {missing}"
        )

    df["Date"] = pd.to_datetime(
        df["Date"], errors="raise"
    ).dt.normalize()

    for column in ["Open", "Close"]:

        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )

    df = df.sort_values(
        ["Ticker", "Date"]
    ).reset_index(drop=True)

    if df.duplicated(["Ticker", "Date"]).any():

        raise ValueError(
            "Duplicate market observations found."
        )

    prices = df[["Open", "Close"]].to_numpy()

    if not np.isfinite(prices).all():

        raise ValueError(
            "Non-finite market prices found."
        )

    if (prices <= 0).any():

        raise ValueError(
            "Invalid market prices found."
        )

    logger.info(
        "Market observations: %s", len(df)
    )

    return df


# ==========================================
# LOAD ML PREDICTIONS
# ==========================================

def load_predictions():

    if not PREDICTIONS_PATH.exists():

        raise FileNotFoundError(
            "Complete Phase C10 first."
        )

    df = pd.read_csv(PREDICTIONS_PATH)

    required_columns = {
        "Date",
        "Ticker",
        "Probability_Up",
    }

    missing = required_columns - set(df.columns)

    if missing:

        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    df["Date"] = pd.to_datetime(
        df["Date"], errors="raise"
    ).dt.normalize()

    df["Probability_Up"] = pd.to_numeric(
        df["Probability_Up"], errors="raise"
    )

    if not df["Probability_Up"].between(0, 1).all():

        raise ValueError(
            "Invalid prediction probabilities."
        )

    if df.duplicated(["Ticker", "Date"]).any():

        raise ValueError(
            "Duplicate predictions found."
        )

    df = df.sort_values(
        ["Ticker", "Date"]
    ).reset_index(drop=True)

    logger.info(
        "Prediction observations: %s", len(df)
    )

    return df


# ==========================================
# GENERATE TRADING SIGNALS
# ==========================================

def generate_signals(predictions):

    signals = predictions.copy()

    signals["Signal"] = np.where(
        signals["Probability_Up"] >= BUY_THRESHOLD,
        "BUY",
        "HOLD",
    )

    logger.info(
        "Signal distribution:\n%s",
        signals["Signal"].value_counts(),
    )

    return signals


# ==========================================
# SINGLE-STOCK BACKTEST
# ==========================================

def backtest_stock(
    ticker,
    market_data,
    signals,
    starting_capital,
):

    prices = (
        market_data[
            market_data["Ticker"] == ticker
        ]
        .sort_values("Date")
        .reset_index(drop=True)
    )

    stock_signals = (
        signals[signals["Ticker"] == ticker]
        .sort_values("Date")
    )

    date_positions = {
        date: index
        for index, date in enumerate(prices["Date"])
    }

    capital = starting_capital

    last_exit_index = -1

    trades = []

    for signal in stock_signals.itertuples(
        index=False
    ):

        if signal.Signal != "BUY":
            continue

        signal_date = signal.Date

        if signal_date not in date_positions:

            raise ValueError(
                f"Missing market date: "
                f"{ticker}, {signal_date}"
            )

        signal_index = date_positions[signal_date]

        # Signal is available after market close.
        # Execute at the next trading day's open.

        entry_index = signal_index + 1

        # Hold for five trading sessions,
        # including the entry session.

        exit_index = (
            entry_index + HOLDING_PERIOD - 1
        )

        # Prevent overlapping positions.

        if entry_index <= last_exit_index:
            continue

        # Skip trades without complete future
        # price observations.

        if exit_index >= len(prices):
            continue

        entry_row = prices.iloc[entry_index]

        exit_row = prices.iloc[exit_index]

        entry_price = float(entry_row["Open"])

        exit_price = float(exit_row["Close"])

        quantity = int(capital // entry_price)

        if quantity <= 0:
            continue

        invested_amount = quantity * entry_price

        exit_value = quantity * exit_price

        profit_loss = exit_value - invested_amount

        capital_before = capital

        capital += profit_loss

        trade_return = (
            exit_price / entry_price - 1
        )

        trades.append({
            "Ticker": ticker,
            "Signal_Date": signal_date,
            "Entry_Date": entry_row["Date"],
            "Exit_Date": exit_row["Date"],
            "Probability_Up": float(
                signal.Probability_Up
            ),
            "Entry_Price": entry_price,
            "Exit_Price": exit_price,
            "Quantity": quantity,
            "Invested_Amount": invested_amount,
            "Exit_Value": exit_value,
            "Profit_Loss": profit_loss,
            "Trade_Return_Pct": trade_return * 100,
            "Capital_Before": capital_before,
            "Capital_After": capital,
        })

        last_exit_index = exit_index

    summary = {
        "ticker": ticker,
        "initial_capital": starting_capital,
        "final_capital": capital,
        "net_profit_loss": capital - starting_capital,
        "return_pct": (
            capital / starting_capital - 1
        ) * 100,
        "total_trades": len(trades),
    }

    return trades, summary


# ==========================================
# RUN BACKTEST FOR ALL STOCKS
# ==========================================

def run_backtest(market_data, signals):

    tickers = sorted(
        signals["Ticker"].unique()
    )

    if not tickers:

        raise ValueError(
            "No stocks available for backtesting."
        )

    missing_tickers = (
        set(tickers) - set(market_data["Ticker"])
    )

    if missing_tickers:

        raise ValueError(
            f"Missing market tickers: {missing_tickers}"
        )

    # Divide total capital equally across stocks.

    capital_per_stock = (
        INITIAL_CAPITAL / len(tickers)
    )

    all_trades = []

    summaries = []

    for ticker in tickers:

        logger.info(
            "Backtesting %s", ticker
        )

        trades, summary = backtest_stock(
            ticker,
            market_data,
            signals,
            capital_per_stock,
        )

        all_trades.extend(trades)

        summaries.append(summary)

    trade_columns = [
        "Ticker",
        "Signal_Date",
        "Entry_Date",
        "Exit_Date",
        "Probability_Up",
        "Entry_Price",
        "Exit_Price",
        "Quantity",
        "Invested_Amount",
        "Exit_Value",
        "Profit_Loss",
        "Trade_Return_Pct",
        "Capital_Before",
        "Capital_After",
    ]

    trades_df = pd.DataFrame(
        all_trades,
        columns=trade_columns,
    )

    if not trades_df.empty:

        trades_df = trades_df.sort_values(
            ["Entry_Date", "Ticker"]
        ).reset_index(drop=True)

    summary_df = pd.DataFrame(summaries)

    return trades_df, summary_df


# ==========================================
# VALIDATE BACKTEST
# ==========================================

def validate_backtest(trades):

    if trades.empty:

        logger.warning(
            "No trades generated at current threshold."
        )

        return

    if not (
        trades["Entry_Date"] > trades["Signal_Date"]
    ).all():

        raise ValueError(
            "Look-ahead execution detected."
        )

    if not (
        trades["Exit_Date"] >= trades["Entry_Date"]
    ).all():

        raise ValueError(
            "Invalid trade exit dates."
        )

    for ticker, group in trades.groupby("Ticker"):

        group = group.sort_values("Entry_Date")

        previous_exit = group["Exit_Date"].shift(1)

        overlapping = (
            group["Entry_Date"] <= previous_exit
        )

        if overlapping.any():

            raise ValueError(
                f"Overlapping trades detected: {ticker}"
            )

    if not np.allclose(
        trades["Capital_After"],
        trades["Capital_Before"] + trades["Profit_Loss"],
    ):

        raise ValueError(
            "Capital accounting validation failed."
        )

    if (
        trades["Invested_Amount"]
        > trades["Capital_Before"] + 1e-8
    ).any():

        raise ValueError(
            "Trade exceeds available capital."
        )

    logger.info(
        "Backtest validation passed."
    )


# ==========================================
# SAVE BACKTEST RESULTS
# ==========================================

def save_results(trades, summaries):

    trades.to_csv(
        REPORT_DIR / "backtest_trades.csv",
        index=False,
    )

    summaries.to_csv(
        REPORT_DIR / "backtest_stock_summary.csv",
        index=False,
    )

    final_capital = float(
        summaries["final_capital"].sum()
    )

    total_profit = (
        final_capital - INITIAL_CAPITAL
    )

    total_trades = len(trades)

    winning_trades = int(
        (trades["Profit_Loss"] > 0).sum()
    )

    losing_trades = int(
        (trades["Profit_Loss"] < 0).sum()
    )

    win_rate = (
        winning_trades / total_trades * 100
        if total_trades > 0
        else 0
    )

    report = {
        "strategy": "ML probability long-only",
        "initial_capital": INITIAL_CAPITAL,
        "final_capital": final_capital,
        "net_profit_loss": total_profit,
        "total_return_pct": (
            total_profit / INITIAL_CAPITAL * 100
        ),
        "total_trades": total_trades,
        "winning_trades": winning_trades,
        "losing_trades": losing_trades,
        "breakeven_trades": (
            total_trades - winning_trades - losing_trades
        ),
        "win_rate_pct": win_rate,
        "buy_threshold": BUY_THRESHOLD,
        "holding_period": HOLDING_PERIOD,
        "capital_allocation": "Equal per stock",
        "execution": "Next trading day open",
        "transaction_costs_included": False,
        "slippage_included": False,
        "previously_evaluated_test_data": True,
        "status": (
            "completed" if total_trades
            else "no_trades"
        ),
    }

    with open(
        REPORT_DIR / "backtest_summary.json",
        "w",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\nBACKTEST RESULTS")
    print("=" * 60)

    print(summaries.to_string(index=False))

    print("\nOVERALL PERFORMANCE")
    print("=" * 60)

    for key, value in report.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    logger.info(
        "Backtesting reports saved successfully."
    )


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    logger.info("PHASE D1 STARTED")

    market_data = load_market_data()

    predictions = load_predictions()

    signals = generate_signals(predictions)

    trades, summaries = run_backtest(
        market_data,
        signals,
    )

    validate_backtest(trades)

    save_results(trades, summaries)

    logger.info(
        "PHASE D1 COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
