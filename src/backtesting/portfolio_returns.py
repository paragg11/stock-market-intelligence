
import json
import logging

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from backtest_engine import (
    ROOT,
    load_market_data,
    load_predictions,
)


# ==========================================
# CONFIGURATION
# ==========================================

REPORT_DIR = ROOT / "data/reports/backtesting"

TRADES_PATH = (
    REPORT_DIR / "cost_adjusted_trades.csv"
)

STOCK_SUMMARY_PATH = (
    REPORT_DIR / "cost_adjusted_stock_summary.csv"
)

SUMMARY_PATH = (
    REPORT_DIR / "cost_adjusted_summary.json"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ==========================================
# LOAD BACKTEST RESULTS
# ==========================================

def load_backtest_results():

    trades = pd.read_csv(TRADES_PATH)

    stock_summary = pd.read_csv(
        STOCK_SUMMARY_PATH
    )

    with open(SUMMARY_PATH) as file:

        summary = json.load(file)

    for column in [
        "Signal_Date",
        "Entry_Date",
        "Exit_Date",
    ]:

        trades[column] = pd.to_datetime(
            trades[column],
            errors="raise",
        ).dt.normalize()

    trades = trades.sort_values(
        ["Entry_Date", "Ticker"]
    ).reset_index(drop=True)

    if stock_summary["ticker"].duplicated().any():

        raise ValueError(
            "Duplicate stock summary rows."
        )

    if not np.isclose(
        stock_summary["initial_capital"].sum(),
        summary["initial_capital"],
    ):

        raise ValueError(
            "Initial capital mismatch."
        )

    logger.info(
        "Loaded %s historical trades",
        len(trades),
    )

    return trades, stock_summary, summary


# ==========================================
# CREATE PORTFOLIO CALENDAR
# ==========================================

def create_calendar(
    market_data,
    predictions,
    trades,
):

    if predictions.empty:

        raise ValueError(
            "Prediction dataset is empty."
        )

    start_date = predictions["Date"].min()

    end_date = predictions["Date"].max()

    if not trades.empty:

        end_date = max(
            end_date,
            trades["Exit_Date"].max(),
        )

    tickers = predictions["Ticker"].unique()

    market_dates = market_data.loc[
        market_data["Ticker"].isin(tickers),
        "Date",
    ]

    calendar = pd.DatetimeIndex(
        sorted(market_dates.unique())
    )

    calendar = calendar[
        (calendar >= start_date)
        & (calendar <= end_date)
    ]

    if calendar.empty:

        raise ValueError(
            "Portfolio calendar is empty."
        )

    logger.info(
        "Backtest period: %s to %s",
        calendar.min(),
        calendar.max(),
    )

    return calendar


# ==========================================
# DAILY SINGLE-STOCK VALUATION
# ==========================================

def calculate_stock_equity(
    ticker,
    initial_capital,
    market_data,
    trades,
    calendar,
):

    prices = (
        market_data.loc[
            market_data["Ticker"] == ticker,
            ["Date", "Close"],
        ]
        .set_index("Date")["Close"]
        .sort_index()
    )

    stock_trades = (
        trades[
            trades["Ticker"] == ticker
        ]
        .sort_values("Entry_Date")
    )

    if not stock_trades.empty:

        if not stock_trades[
            "Entry_Date"
        ].isin(calendar).all():

            raise ValueError(
                "Entry date outside calendar."
            )

        if not stock_trades[
            "Exit_Date"
        ].isin(calendar).all():

            raise ValueError(
                "Exit date outside calendar."
            )

        if (
            stock_trades["Entry_Date"]
            > stock_trades["Exit_Date"]
        ).any():

            raise ValueError(
                "Invalid trade dates."
            )

    entries = {}

    exits = {}

    for trade in stock_trades.itertuples(
        index=False
    ):

        entries.setdefault(
            trade.Entry_Date, []
        ).append(trade)

        exits.setdefault(
            trade.Exit_Date, []
        ).append(trade)

    cash = float(initial_capital)

    realized_pnl = 0.0

    position = None

    records = []

    # Forward-fill only from past observations.
    # Never backfill using future prices.

    daily_prices = (
        prices.reindex(
            prices.index.union(calendar)
        )
        .sort_index()
        .ffill()
        .reindex(calendar)
    )

    for date in calendar:

        # Process purchases before exits.
        # This also supports same-day exits.

        for trade in entries.get(date, []):

            if position is not None:

                raise ValueError(
                    f"Overlapping position: {ticker}"
                )

            if trade.Invested_Amount > cash + 1e-6:

                raise ValueError(
                    f"Insufficient cash: {ticker}"
                )

            if not np.isclose(
                cash,
                trade.Capital_Before,
            ):

                raise ValueError(
                    "Trade starting capital mismatch."
                )

            cash -= trade.Invested_Amount

            position = trade

        # Process exits.

        for trade in exits.get(date, []):

            if position is None:

                raise ValueError(
                    f"Exit without position: {ticker}"
                )

            if (
                position.Entry_Date
                != trade.Entry_Date
            ):

                raise ValueError(
                    "Trade identity mismatch."
                )

            cash += trade.Exit_Value

            realized_pnl += trade.Profit_Loss

            position = None

            if not np.isclose(
                cash,
                trade.Capital_After,
            ):

                raise ValueError(
                    "Trade ending capital mismatch."
                )

        market_value = 0.0

        unrealized_pnl = 0.0

        invested_capital = 0.0

        quantity = 0

        if position is not None:

            close_price = daily_prices.loc[date]

            if pd.isna(close_price):

                raise ValueError(
                    f"Missing valuation price: {ticker}"
                )

            quantity = int(position.Quantity)

            invested_capital = float(
                position.Invested_Amount
            )

            market_value = (
                quantity * float(close_price)
            )

            unrealized_pnl = (
                market_value - invested_capital
            )

        equity = cash + market_value

        if cash < -1e-6:

            raise ValueError(
                "Negative portfolio cash."
            )

        if not np.isclose(

            equity - initial_capital,

            realized_pnl + unrealized_pnl,

        ):

            raise ValueError(
                "Daily P&L reconciliation failed."
            )

        records.append({

            "Date": date,

            "Ticker": ticker,

            "Cash": cash,

            "Quantity": quantity,

            "Invested_Capital": invested_capital,

            "Market_Value": market_value,

            "Equity": equity,

            "Realized_PnL": realized_pnl,

            "Unrealized_PnL": unrealized_pnl,

            "Open_Position": int(
                position is not None
            ),
        })

    if position is not None:

        raise ValueError(
            "Unclosed position at end of backtest."
        )

    return pd.DataFrame(records)


# ==========================================
# BUILD DAILY PORTFOLIO
# ==========================================

def build_portfolio(
    market_data,
    trades,
    stock_summary,
    calendar,
):

    stock_records = []

    known_tickers = set(
        stock_summary["ticker"]
    )

    if not set(trades["Ticker"]).issubset(
        known_tickers
    ):

        raise ValueError(
            "Trade ticker missing from summary."
        )

    for row in stock_summary.itertuples(
        index=False
    ):

        logger.info(
            "Valuing portfolio: %s",
            row.ticker,
        )

        stock_equity = calculate_stock_equity(

            row.ticker,

            float(row.initial_capital),

            market_data,

            trades,

            calendar,
        )

        if not np.isclose(

            stock_equity["Equity"].iloc[-1],

            row.final_capital,

        ):

            raise ValueError(
                f"Final equity mismatch: {row.ticker}"
            )

        stock_records.append(stock_equity)

    if not stock_records:

        raise ValueError(
            "No portfolio stocks available."
        )

    stock_daily = pd.concat(
        stock_records,
        ignore_index=True,
    )

    columns = [

        "Cash",

        "Invested_Capital",

        "Market_Value",

        "Equity",

        "Realized_PnL",

        "Unrealized_PnL",

        "Open_Position",
    ]

    portfolio = (

        stock_daily.groupby("Date")[columns]

        .sum()

        .reset_index()

        .sort_values("Date")

        .reset_index(drop=True)
    )

    portfolio = portfolio.rename(
        columns={
            "Open_Position": "Open_Positions"
        }
    )

    initial_capital = float(
        stock_summary["initial_capital"].sum()
    )

    previous_equity = (
        portfolio["Equity"]
        .shift(1)
        .fillna(initial_capital)
    )

    if (previous_equity <= 0).any():

        raise ValueError(
            "Non-positive portfolio equity."
        )

    portfolio["Daily_Return"] = (

        portfolio["Equity"]
        / previous_equity - 1
    )

    portfolio["Cumulative_Return"] = (

        portfolio["Equity"]
        / initial_capital - 1
    )

    portfolio["Daily_Return_Pct"] = (

        portfolio["Daily_Return"] * 100
    )

    portfolio["Cumulative_Return_Pct"] = (

        portfolio["Cumulative_Return"] * 100
    )

    portfolio["Exposure_Pct"] = (

        portfolio["Market_Value"]
        / portfolio["Equity"] * 100
    )

    return portfolio, stock_daily


# ==========================================
# VALIDATE PORTFOLIO ACCOUNTING
# ==========================================

def validate_portfolio(
    portfolio,
    summary,
):

    if portfolio.empty:

        raise ValueError(
            "Empty portfolio results."
        )

    if not np.allclose(

        portfolio["Cash"]
        + portfolio["Market_Value"],

        portfolio["Equity"],

    ):

        raise ValueError(
            "Portfolio equity reconciliation failed."
        )

    if not np.allclose(

        portfolio["Equity"]
        - summary["initial_capital"],

        portfolio["Realized_PnL"]
        + portfolio["Unrealized_PnL"],

    ):

        raise ValueError(
            "Portfolio P&L reconciliation failed."
        )

    if not np.isclose(

        portfolio["Equity"].iloc[-1],

        summary["final_capital"],

    ):

        raise ValueError(
            "D3 and D4 final capital mismatch."
        )

    compounded_return = (

        (1 + portfolio["Daily_Return"])
        .prod() - 1
    )

    if not np.isclose(

        compounded_return,

        portfolio["Cumulative_Return"].iloc[-1],

    ):

        raise ValueError(
            "Return compounding validation failed."
        )

    if not np.isfinite(

        portfolio.select_dtypes(
            include=np.number
        ).to_numpy()

    ).all():

        raise ValueError(
            "Non-finite portfolio values."
        )

    logger.info(
        "All portfolio validations passed."
    )


# ==========================================
# GENERATE PORTFOLIO CHARTS
# ==========================================

def generate_charts(
    portfolio,
    initial_capital,
):

    # Equity curve

    plt.figure(figsize=(12, 6))

    plt.plot(

        portfolio["Date"],

        portfolio["Equity"],

        label="Portfolio equity",
    )

    plt.axhline(

        initial_capital,

        linestyle="--",

        label="Initial capital",
    )

    plt.title("Portfolio Equity Curve")

    plt.xlabel("Date")

    plt.ylabel("Portfolio Value (INR)")

    plt.legend()

    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(

        REPORT_DIR
        / "portfolio_equity_curve.png",

        dpi=200,
    )

    plt.close()

    # Cumulative returns

    plt.figure(figsize=(12, 6))

    plt.plot(

        portfolio["Date"],

        portfolio["Cumulative_Return_Pct"],
    )

    plt.axhline(
        0,
        linestyle="--",
    )

    plt.title("Cumulative Portfolio Returns")

    plt.xlabel("Date")

    plt.ylabel("Return (%)")

    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(

        REPORT_DIR
        / "portfolio_cumulative_returns.png",

        dpi=200,
    )

    plt.close()

    # Cash and market exposure

    plt.figure(figsize=(12, 6))

    plt.stackplot(

        portfolio["Date"],

        portfolio["Cash"],

        portfolio["Market_Value"],

        labels=[
            "Available cash",
            "Market value",
        ],
    )

    plt.title("Portfolio Capital Allocation")

    plt.xlabel("Date")

    plt.ylabel("Capital (INR)")

    plt.legend(loc="upper left")

    plt.tight_layout()

    plt.savefig(

        REPORT_DIR
        / "portfolio_capital_allocation.png",

        dpi=200,
    )

    plt.close()


# ==========================================
# SAVE PORTFOLIO REPORTS
# ==========================================

def save_results(
    portfolio,
    stock_daily,
    summary,
):

    portfolio.to_csv(

        REPORT_DIR
        / "portfolio_daily_equity.csv",

        index=False,
    )

    stock_daily.to_csv(

        REPORT_DIR
        / "portfolio_stock_daily_equity.csv",

        index=False,
    )

    initial_capital = float(
        summary["initial_capital"]
    )

    final_equity = float(
        portfolio["Equity"].iloc[-1]
    )

    report = {

        "initial_capital":
            initial_capital,

        "final_equity":
            final_equity,

        "net_profit_loss":
            final_equity - initial_capital,

        "total_return_pct":
            float(
                portfolio[
                    "Cumulative_Return_Pct"
                ].iloc[-1]
            ),

        "start_date":
            str(portfolio["Date"].min().date()),

        "end_date":
            str(portfolio["Date"].max().date()),

        "trading_sessions":
            len(portfolio),

        "positive_return_days":
            int(
                (portfolio["Daily_Return"] > 0)
                .sum()
            ),

        "negative_return_days":
            int(
                (portfolio["Daily_Return"] < 0)
                .sum()
            ),

        "average_daily_return_pct":
            float(
                portfolio["Daily_Return_Pct"]
                .mean()
            ),

        "best_daily_return_pct":
            float(
                portfolio["Daily_Return_Pct"]
                .max()
            ),

        "worst_daily_return_pct":
            float(
                portfolio["Daily_Return_Pct"]
                .min()
            ),

        "average_exposure_pct":
            float(
                portfolio["Exposure_Pct"].mean()
            ),

        "maximum_open_positions":
            int(
                portfolio["Open_Positions"].max()
            ),

        "total_trades":
            int(summary["total_trades"]),

        "transaction_costs_included":
            True,

        "valuation_method":
            "Daily closing price mark-to-market",

        "capital_allocation":
            "Independent equal-capital stock sleeves",

        "open_position_exit_costs_reserved":
            False,

        "previously_evaluated_test_data":
            True,

        "accounting_validated":
            True,
    }

    with open(

        REPORT_DIR / "portfolio_summary.json",

        "w",

    ) as file:

        json.dump(

            report,

            file,

            indent=4,

            allow_nan=False,
        )

    print("\nPORTFOLIO PERFORMANCE")

    print("=" * 60)

    print(json.dumps(report, indent=4))


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    logger.info("PHASE D4 STARTED")

    market_data = load_market_data()

    predictions = load_predictions()

    trades, stock_summary, summary = (
        load_backtest_results()
    )

    calendar = create_calendar(

        market_data,

        predictions,

        trades,
    )

    portfolio, stock_daily = build_portfolio(

        market_data,

        trades,

        stock_summary,

        calendar,
    )

    validate_portfolio(

        portfolio,

        summary,
    )

    generate_charts(

        portfolio,

        summary["initial_capital"],
    )

    save_results(

        portfolio,

        stock_daily,

        summary,
    )

    logger.info(
        "PHASE D4 COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
