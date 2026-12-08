
import json
import logging

import numpy as np
import pandas as pd

from backtest_engine import (
    ROOT,
    INITIAL_CAPITAL,
    load_market_data,
    load_predictions,
    validate_backtest,
)


# ==========================================
# STRATEGY CONFIGURATION
# ==========================================

REPORT_DIR = ROOT / "data/reports/backtesting"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

BUY_THRESHOLD = 0.60
STOP_LOSS_PCT = 0.03
TAKE_PROFIT_PCT = 0.06
MAX_HOLDING_PERIOD = 5

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


TRADE_COLUMNS = [
    "Ticker",
    "Signal_Date",
    "Entry_Date",
    "Exit_Date",
    "Probability_Up",
    "Entry_Price",
    "Exit_Price",
    "Stop_Loss",
    "Take_Profit",
    "Quantity",
    "Holding_Days",
    "Exit_Reason",
    "Invested_Amount",
    "Exit_Value",
    "Profit_Loss",
    "Trade_Return_Pct",
    "Capital_Before",
    "Capital_After",
]


# ==========================================
# VALIDATE CONFIGURATION
# ==========================================

def validate_configuration():

    if not 0 <= BUY_THRESHOLD <= 1:
        raise ValueError("Invalid buy threshold.")

    if not 0 < STOP_LOSS_PCT < 1:
        raise ValueError("Invalid stop-loss.")

    if TAKE_PROFIT_PCT <= 0:
        raise ValueError("Invalid profit target.")

    if MAX_HOLDING_PERIOD < 1:
        raise ValueError("Invalid holding period.")

    if INITIAL_CAPITAL <= 0:
        raise ValueError("Invalid initial capital.")


# ==========================================
# VALIDATE OHLC MARKET DATA
# ==========================================

def validate_market_data(df):

    columns = ["Open", "High", "Low", "Close"]

    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing OHLC columns: {missing}"
        )

    df = df.copy()

    for column in columns:

        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )

    values = df[columns].to_numpy()

    if not np.isfinite(values).all():
        raise ValueError("Non-finite OHLC prices.")

    if (values <= 0).any():
        raise ValueError("Invalid OHLC prices.")

    invalid_high = (
        df["High"]
        < df[["Open", "Close", "Low"]].max(axis=1)
    )

    invalid_low = (
        df["Low"]
        > df[["Open", "Close", "High"]].min(axis=1)
    )

    if invalid_high.any() or invalid_low.any():

        raise ValueError(
            "Inconsistent OHLC market data."
        )

    return df


# ==========================================
# GENERATE ENTRY SIGNALS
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
# CALCULATE EXIT LEVELS
# ==========================================

def calculate_exit_levels(entry_price):

    stop_loss = entry_price * (
        1 - STOP_LOSS_PCT
    )

    take_profit = entry_price * (
        1 + TAKE_PROFIT_PCT
    )

    return stop_loss, take_profit


# ==========================================
# DETERMINE EXIT
# ==========================================

def determine_exit(
    prices,
    entry_index,
    stop_loss,
    take_profit,
):

    last_index = (
        entry_index + MAX_HOLDING_PERIOD - 1
    )

    if last_index >= len(prices):
        return None

    for index in range(
        entry_index, last_index + 1
    ):

        row = prices.iloc[index]

        open_price = float(row["Open"])
        high_price = float(row["High"])
        low_price = float(row["Low"])
        close_price = float(row["Close"])

        # Check opening gaps first.
        # Entry session starts at the entry open.

        if index > entry_index:

            if open_price <= stop_loss:

                return (
                    index,
                    open_price,
                    "STOP_LOSS_GAP",
                )

            if open_price >= take_profit:

                return (
                    index,
                    open_price,
                    "TAKE_PROFIT_GAP",
                )

        stop_hit = low_price <= stop_loss

        target_hit = high_price >= take_profit

        # Daily OHLC cannot determine which
        # level was reached first.
        # Use the conservative stop-first rule.

        if stop_hit and target_hit:

            return (
                index,
                stop_loss,
                "BOTH_HIT_STOP_FIRST",
            )

        if stop_hit:

            return (
                index,
                stop_loss,
                "STOP_LOSS",
            )

        if target_hit:

            return (
                index,
                take_profit,
                "TAKE_PROFIT",
            )

        if index == last_index:

            return (
                index,
                close_price,
                "TIME_EXIT",
            )

    return None


# ==========================================
# BACKTEST SINGLE STOCK
# ==========================================

def backtest_stock(
    ticker,
    market_data,
    signals,
    initial_capital,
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

    capital = float(initial_capital)

    last_exit_index = -1

    trades = []

    for signal in stock_signals.itertuples(
        index=False
    ):

        if signal.Signal != "BUY":
            continue

        if signal.Date not in date_positions:

            raise ValueError(
                f"Missing market date: "
                f"{ticker}, {signal.Date}"
            )

        signal_index = date_positions[
            signal.Date
        ]

        entry_index = signal_index + 1

        if entry_index >= len(prices):
            continue

        # Prevent overlapping positions.

        if entry_index <= last_exit_index:
            continue

        # Require a complete holding window.

        if (
            entry_index + MAX_HOLDING_PERIOD - 1
            >= len(prices)
        ):
            continue

        entry_row = prices.iloc[entry_index]

        entry_price = float(entry_row["Open"])

        quantity = int(capital // entry_price)

        if quantity <= 0:
            continue

        stop_loss, take_profit = (
            calculate_exit_levels(entry_price)
        )

        exit_result = determine_exit(
            prices,
            entry_index,
            stop_loss,
            take_profit,
        )

        if exit_result is None:
            continue

        exit_index, exit_price, exit_reason = (
            exit_result
        )

        exit_row = prices.iloc[exit_index]

        invested_amount = quantity * entry_price

        exit_value = quantity * exit_price

        profit_loss = (
            exit_value - invested_amount
        )

        capital_before = capital

        capital += profit_loss

        trade_return = (
            exit_price / entry_price - 1
        ) * 100

        trades.append({

            "Ticker": ticker,

            "Signal_Date": signal.Date,

            "Entry_Date": entry_row["Date"],

            "Exit_Date": exit_row["Date"],

            "Probability_Up": float(
                signal.Probability_Up
            ),

            "Entry_Price": entry_price,

            "Exit_Price": exit_price,

            "Stop_Loss": stop_loss,

            "Take_Profit": take_profit,

            "Quantity": quantity,

            "Holding_Days": (
                exit_index - entry_index + 1
            ),

            "Exit_Reason": exit_reason,

            "Invested_Amount": invested_amount,

            "Exit_Value": exit_value,

            "Profit_Loss": profit_loss,

            "Trade_Return_Pct": trade_return,

            "Capital_Before": capital_before,

            "Capital_After": capital,
        })

        last_exit_index = exit_index

    summary = {

        "ticker": ticker,

        "initial_capital": initial_capital,

        "final_capital": capital,

        "net_profit_loss": (
            capital - initial_capital
        ),

        "return_pct": (
            capital / initial_capital - 1
        ) * 100,

        "total_trades": len(trades),
    }

    return trades, summary


# ==========================================
# RUN ADVANCED BACKTEST
# ==========================================

def run_strategy(market_data, signals):

    tickers = sorted(
        signals["Ticker"].unique()
    )

    if not tickers:

        raise ValueError(
            "No stocks available."
        )

    missing_tickers = (
        set(tickers)
        - set(market_data["Ticker"])
    )

    if missing_tickers:

        raise ValueError(
            f"Missing tickers: {missing_tickers}"
        )

    capital_per_stock = (
        INITIAL_CAPITAL / len(tickers)
    )

    all_trades = []

    summaries = []

    for ticker in tickers:

        logger.info(
            "Backtesting strategy for %s",
            ticker,
        )

        trades, summary = backtest_stock(
            ticker,
            market_data,
            signals,
            capital_per_stock,
        )

        all_trades.extend(trades)

        summaries.append(summary)

    trades_df = pd.DataFrame(
        all_trades,
        columns=TRADE_COLUMNS,
    )

    if not trades_df.empty:

        trades_df = trades_df.sort_values(
            ["Entry_Date", "Ticker"]
        ).reset_index(drop=True)

    summary_df = pd.DataFrame(summaries)

    return trades_df, summary_df


# ==========================================
# VALIDATE STRATEGY RESULTS
# ==========================================

def validate_strategy(trades):

    validate_backtest(trades)

    if trades.empty:
        return

    if not trades["Holding_Days"].between(
        1, MAX_HOLDING_PERIOD
    ).all():

        raise ValueError(
            "Invalid holding period detected."
        )

    if not (
        trades["Probability_Up"] >= BUY_THRESHOLD
    ).all():

        raise ValueError(
            "Invalid entry probability."
        )

    if not (
        trades["Stop_Loss"] < trades["Entry_Price"]
    ).all():

        raise ValueError(
            "Invalid stop-loss level."
        )

    if not (
        trades["Take_Profit"] > trades["Entry_Price"]
    ).all():

        raise ValueError(
            "Invalid profit target."
        )

    logger.info(
        "Advanced strategy validation passed."
    )


# ==========================================
# SAVE STRATEGY RESULTS
# ==========================================

def save_results(trades, summaries):

    trades.to_csv(
        REPORT_DIR / "advanced_strategy_trades.csv",
        index=False,
    )

    summaries.to_csv(
        REPORT_DIR / "advanced_strategy_stock_summary.csv",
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

    exit_distribution = {
        str(reason): int(count)
        for reason, count in
        trades["Exit_Reason"].value_counts().items()
    }

    report = {

        "strategy": "Advanced ML long-only",

        "initial_capital": INITIAL_CAPITAL,

        "final_capital": final_capital,

        "net_profit_loss": total_profit,

        "total_return_pct": (
            total_profit / INITIAL_CAPITAL
        ) * 100,

        "total_trades": total_trades,

        "winning_trades": winning_trades,

        "losing_trades": losing_trades,

        "breakeven_trades": (
            total_trades
            - winning_trades
            - losing_trades
        ),

        "win_rate_pct": (
            winning_trades / total_trades * 100
            if total_trades else 0
        ),

        "buy_threshold": BUY_THRESHOLD,

        "stop_loss_pct": STOP_LOSS_PCT * 100,

        "take_profit_pct": TAKE_PROFIT_PCT * 100,

        "risk_reward_ratio": (
            TAKE_PROFIT_PCT / STOP_LOSS_PCT
        ),

        "max_holding_period": MAX_HOLDING_PERIOD,

        "average_holding_days": (
            float(trades["Holding_Days"].mean())
            if total_trades else 0
        ),

        "exit_reason_distribution": (
            exit_distribution
        ),

        "execution": "Next trading day open",

        "intraday_conflict_rule": (
            "Conservative stop-loss first"
        ),

        "transaction_costs_included": False,

        "slippage_included": False,

        "previously_evaluated_test_data": True,

        "status": (
            "completed" if total_trades
            else "no_trades"
        ),
    }

    with open(
        REPORT_DIR / "advanced_strategy_summary.json",
        "w",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\nADVANCED STRATEGY RESULTS")
    print("=" * 65)

    print(summaries.to_string(index=False))

    print("\nOVERALL PERFORMANCE")
    print("=" * 65)

    print(json.dumps(report, indent=4))

    logger.info(
        "Advanced strategy reports saved."
    )


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    logger.info("PHASE D2 STARTED")

    validate_configuration()

    market_data = load_market_data()

    market_data = validate_market_data(
        market_data
    )

    predictions = load_predictions()

    signals = generate_signals(predictions)

    trades, summaries = run_strategy(
        market_data,
        signals,
    )

    validate_strategy(trades)

    save_results(trades, summaries)

    logger.info(
        "PHASE D2 COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
