
import json
import logging
from dataclasses import asdict

import numpy as np
import pandas as pd

from backtest_engine import (
    ROOT,
    INITIAL_CAPITAL,
    load_market_data,
    load_predictions,
    validate_backtest,
)

from trading_strategy import (
    BUY_THRESHOLD,
    MAX_HOLDING_PERIOD,
    STOP_LOSS_PCT,
    TAKE_PROFIT_PCT,
    validate_configuration,
    validate_market_data,
    generate_signals,
    calculate_exit_levels,
    determine_exit,
)

from transaction_costs import (
    DEFAULT_COST_CONFIG,
    apply_slippage,
    calculate_affordable_quantity,
    calculate_trade_costs,
)


# ==========================================
# CONFIGURATION
# ==========================================

REPORT_DIR = ROOT / "data/reports/backtesting"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CONFIG = DEFAULT_COST_CONFIG

logger = logging.getLogger(__name__)

TRADE_COLUMNS = [

    "Ticker",
    "Signal_Date",
    "Entry_Date",
    "Exit_Date",
    "Probability_Up",

    "Entry_Price",
    "Exit_Price",

    "Executed_Buy_Price",
    "Executed_Sell_Price",

    "Stop_Loss",
    "Take_Profit",

    "Quantity",
    "Holding_Days",
    "Exit_Reason",

    "Invested_Amount",
    "Exit_Value",

    "Gross_Profit",
    "Transaction_Charges",
    "Slippage_Cost",
    "Total_Cost",

    "Profit_Loss",
    "Trade_Return_Pct",

    "Capital_Before",
    "Capital_After",
]

CHARGE_TYPES = [

    "brokerage",
    "stt",
    "exchange",
    "sebi",
    "gst",
    "stamp_duty",
    "dp_charges",
]

TRADE_COLUMNS += CHARGE_TYPES


# ==========================================
# BACKTEST SINGLE STOCK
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

        signals[
            signals["Ticker"] == ticker
        ]

        .sort_values("Date")
    )

    date_positions = {

        date: index

        for index, date
        in enumerate(prices["Date"])
    }

    capital = float(starting_capital)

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

        entry_index = (
            date_positions[signal.Date] + 1
        )

        if entry_index <= last_exit_index:
            continue

        if (
            entry_index + MAX_HOLDING_PERIOD - 1
            >= len(prices)
        ):
            continue

        entry_row = prices.iloc[entry_index]

        entry_price = float(entry_row["Open"])

        quantity = calculate_affordable_quantity(
            capital,
            entry_price,
            CONFIG,
        )

        if quantity <= 0:
            continue

        executed_entry = apply_slippage(
            entry_price,
            "BUY",
            CONFIG,
        )

        stop_loss, take_profit = (
            calculate_exit_levels(
                executed_entry
            )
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

        costs = calculate_trade_costs(
            entry_price,
            exit_price,
            quantity,
            CONFIG,
        )

        capital_before = capital

        capital += costs["net_profit"]

        trade = {

            "Ticker": ticker,

            "Signal_Date": signal.Date,

            "Entry_Date": entry_row["Date"],

            "Exit_Date": exit_row["Date"],

            "Probability_Up": float(
                signal.Probability_Up
            ),

            "Entry_Price": entry_price,

            "Exit_Price": exit_price,

            "Executed_Buy_Price":
                costs["executed_buy_price"],

            "Executed_Sell_Price":
                costs["executed_sell_price"],

            "Stop_Loss": stop_loss,

            "Take_Profit": take_profit,

            "Quantity": quantity,

            "Holding_Days": (
                exit_index - entry_index + 1
            ),

            "Exit_Reason": exit_reason,

            "Invested_Amount":
                costs["invested_amount"],

            "Exit_Value":
                costs["net_exit_value"],

            "Gross_Profit":
                costs["gross_profit"],

            "Transaction_Charges":
                costs["transaction_charges"],

            "Slippage_Cost":
                costs["slippage_cost"],

            "Total_Cost":
                costs["total_cost"],

            "Profit_Loss":
                costs["net_profit"],

            "Trade_Return_Pct":
                costs["net_return_pct"],

            "Capital_Before": capital_before,

            "Capital_After": capital,
        }

        for charge in CHARGE_TYPES:

            trade[charge] = (

                costs["buy_charges"][charge]

                + costs["sell_charges"][charge]
            )

        trades.append(trade)

        last_exit_index = exit_index

    summary = {

        "ticker": ticker,

        "initial_capital": starting_capital,

        "final_capital": capital,

        "gross_profit": sum(
            t["Gross_Profit"] for t in trades
        ),

        "total_cost": sum(
            t["Total_Cost"] for t in trades
        ),

        "net_profit_loss": (
            capital - starting_capital
        ),

        "return_pct": (
            capital / starting_capital - 1
        ) * 100,

        "total_trades": len(trades),
    }

    return trades, summary


# ==========================================
# RUN COST-ADJUSTED BACKTEST
# ==========================================

def run_backtest(market_data, signals):

    tickers = sorted(
        signals["Ticker"].unique()
    )

    if not tickers:
        raise ValueError("No stocks available.")

    missing = (
        set(tickers) - set(market_data["Ticker"])
    )

    if missing:
        raise ValueError(
            f"Missing market tickers: {missing}"
        )

    capital_per_stock = (
        INITIAL_CAPITAL / len(tickers)
    )

    all_trades = []

    summaries = []

    for ticker in tickers:

        logger.info(
            "Cost-adjusted backtest: %s",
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

    return trades_df, pd.DataFrame(summaries)


# ==========================================
# VALIDATE COST ACCOUNTING
# ==========================================

def validate_results(trades, summaries):

    validate_backtest(trades)

    if not trades.empty:

        if not np.allclose(

            trades["Gross_Profit"]
            - trades["Total_Cost"],

            trades["Profit_Loss"],
        ):

            raise ValueError(
                "Net profit accounting failed."
            )

        if not np.allclose(

            trades["Transaction_Charges"]
            + trades["Slippage_Cost"],

            trades["Total_Cost"],
        ):

            raise ValueError(
                "Transaction cost validation failed."
            )

        if not np.allclose(

            trades["Exit_Value"]
            - trades["Invested_Amount"],

            trades["Profit_Loss"],
        ):

            raise ValueError(
                "Cash flow validation failed."
            )

        if not np.allclose(

            trades[CHARGE_TYPES].sum(axis=1),

            trades["Transaction_Charges"],
        ):

            raise ValueError(
                "Charge breakdown validation failed."
            )

        if (trades["Total_Cost"] < 0).any():

            raise ValueError(
                "Negative execution cost detected."
            )

    if not np.isclose(

        summaries["final_capital"].sum(),

        INITIAL_CAPITAL
        + trades["Profit_Loss"].sum(),
    ):

        raise ValueError(
            "Portfolio capital validation failed."
        )

    logger.info(
        "All cost accounting validations passed."
    )


# ==========================================
# SAVE REPORTS
# ==========================================

def save_results(trades, summaries):

    trades.to_csv(

        REPORT_DIR
        / "cost_adjusted_trades.csv",

        index=False,
    )

    summaries.to_csv(

        REPORT_DIR
        / "cost_adjusted_stock_summary.csv",

        index=False,
    )

    gross_profit = float(
        trades["Gross_Profit"].sum()
    )

    total_charges = float(
        trades["Transaction_Charges"].sum()
    )

    slippage = float(
        trades["Slippage_Cost"].sum()
    )

    total_cost = float(
        trades["Total_Cost"].sum()
    )

    net_profit = float(
        trades["Profit_Loss"].sum()
    )

    total_trades = len(trades)

    winning_trades = int(
        (trades["Profit_Loss"] > 0).sum()
    )

    losing_trades = int(
        (trades["Profit_Loss"] < 0).sum()
    )

    charge_breakdown = {

        charge: float(trades[charge].sum())

        for charge in CHARGE_TYPES
    }

    pd.DataFrame([

        {
            "charge": charge,
            "amount": amount,
        }

        for charge, amount
        in charge_breakdown.items()

    ] + [

        {
            "charge": "slippage",
            "amount": slippage,
        }

    ]).to_csv(

        REPORT_DIR
        / "transaction_cost_breakdown.csv",

        index=False,
    )

    report = {

        "strategy":
            "Cost-adjusted ML long-only",

        "initial_capital":
            INITIAL_CAPITAL,

        "final_capital":
            float(summaries["final_capital"].sum()),

        "gross_profit":
            gross_profit,

        "transaction_charges":
            total_charges,

        "slippage_cost":
            slippage,

        "total_execution_cost":
            total_cost,

        "net_profit":
            net_profit,

        "gross_return_pct":
            gross_profit / INITIAL_CAPITAL * 100,

        "net_return_pct":
            net_profit / INITIAL_CAPITAL * 100,

        "cost_drag_pct":
            total_cost / INITIAL_CAPITAL * 100,

        "total_trades":
            total_trades,

        "winning_trades":
            winning_trades,

        "losing_trades":
            losing_trades,

        "breakeven_trades":
            total_trades
            - winning_trades
            - losing_trades,

        "win_rate_pct": (

            winning_trades / total_trades * 100

            if total_trades else 0
        ),

        "average_cost_per_trade": (

            total_cost / total_trades

            if total_trades else 0
        ),

        "buy_threshold":
            BUY_THRESHOLD,

        "stop_loss_pct":
            STOP_LOSS_PCT * 100,

        "take_profit_pct":
            TAKE_PROFIT_PCT * 100,

        "max_holding_period":
            MAX_HOLDING_PERIOD,

        "transaction_costs_included":
            True,

        "slippage_included":
            True,

        "cost_configuration":
            asdict(CONFIG),

        "charge_breakdown":
            charge_breakdown,

        "cost_rates_verified":
            False,

        "previously_evaluated_test_data":
            True,

        "status": (
            "completed"
            if total_trades else "no_trades"
        ),
    }

    with open(

        REPORT_DIR
        / "cost_adjusted_summary.json",

        "w",

    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\nCOST-ADJUSTED BACKTEST RESULTS")

    print("=" * 60)

    print(summaries.to_string(index=False))

    print("\nOVERALL PERFORMANCE")

    print("=" * 60)

    print(json.dumps(report, indent=4))


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    logger.info("PHASE D3 STARTED")

    validate_configuration()

    market_data = validate_market_data(
        load_market_data()
    )

    predictions = load_predictions()

    signals = generate_signals(predictions)

    trades, summaries = run_backtest(
        market_data,
        signals,
    )

    validate_results(
        trades,
        summaries,
    )

    save_results(
        trades,
        summaries,
    )

    logger.info(
        "PHASE D3 COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
