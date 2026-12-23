
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "data/reports/backtesting"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

BENCHMARK = "^NSEI"

TRADING_DAYS = 252

RISK_FREE_RATE = 0.06

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ==========================================
# LOAD STRATEGY RESULTS
# ==========================================

def load_strategy():

    portfolio = pd.read_csv(
        REPORT_DIR / "portfolio_daily_equity.csv"
    )

    stock_daily = pd.read_csv(
        REPORT_DIR / "portfolio_stock_daily_equity.csv"
    )

    with open(
        REPORT_DIR / "portfolio_summary.json"
    ) as file:
        summary = json.load(file)

    portfolio["Date"] = pd.to_datetime(
        portfolio["Date"], errors="raise"
    ).dt.normalize()

    portfolio = portfolio.sort_values(
        "Date"
    ).reset_index(drop=True)

    if len(portfolio) < 2:
        raise ValueError(
            "Insufficient portfolio history."
        )

    if portfolio["Date"].duplicated().any():
        raise ValueError(
            "Duplicate portfolio dates."
        )

    tickers = sorted(
        stock_daily["Ticker"].unique().tolist()
    )

    initial_capital = float(
        summary["initial_capital"]
    )

    if not tickers or initial_capital <= 0:
        raise ValueError(
            "Invalid portfolio configuration."
        )

    equity = portfolio["Equity"].to_numpy(
        dtype=float
    )

    if not np.isfinite(equity).all() or (
        equity <= 0
    ).any():
        raise ValueError(
            "Invalid strategy equity."
        )

    previous = np.r_[
        initial_capital, equity[:-1]
    ]

    if not np.allclose(
        portfolio["Daily_Return"],
        equity / previous - 1,
    ):
        raise ValueError(
            "Strategy returns do not reconcile."
        )

    logger.info("Stocks: %s", tickers)

    logger.info(
        "Backtest period: %s to %s",
        portfolio["Date"].min(),
        portfolio["Date"].max(),
    )

    return portfolio, tickers, initial_capital


# ==========================================
# DOWNLOAD HISTORICAL MARKET DATA
# ==========================================

def download_prices(ticker, start, end):

    logger.info("Downloading %s", ticker)

    data = yf.download(
        ticker,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    if data.empty:
        raise ValueError(
            f"No market data for {ticker}"
        )

    close = data["Close"]

    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    close = close.astype(float).dropna()

    close.index = pd.DatetimeIndex(
        close.index
    ).tz_localize(None).normalize()

    close = close.sort_index()

    if close.index.duplicated().any():
        raise ValueError(
            f"Duplicate market dates: {ticker}"
        )

    if not np.isfinite(close).all() or (
        close <= 0
    ).any():
        raise ValueError(
            f"Invalid prices: {ticker}"
        )

    close.name = ticker

    return close


# ==========================================
# ALIGN BENCHMARK TRADING DATES
# ==========================================


def align_prices(prices, calendar):

    calendar = pd.DatetimeIndex(calendar)

    prices = prices.sort_index()

    previous_prices = prices.loc[
        prices.index < calendar[0]
    ]

    if previous_prices.empty:
        raise ValueError(
            "Missing pre-backtest closing price."
        )

    baseline = float(previous_prices.iloc[-1])

    aligned = prices.reindex(calendar)

    missing_dates = aligned[
        aligned.isna()
    ].index

    if len(missing_dates) > 0:

        logger.warning(
            "Missing benchmark prices on: %s",
            missing_dates.tolist(),
        )

        # Use only previously available prices.
        # Allow a maximum of one missing session.

        aligned = (
            prices.reindex(
                prices.index.union(calendar)
            )
            .sort_index()
            .ffill(limit=1)
            .reindex(calendar)
        )

    if aligned.isna().any():

        raise ValueError(
            "Unresolved benchmark price gaps."
        )

    return aligned, baseline



# ==========================================
# CREATE BENCHMARK EQUITY CURVE
# ==========================================

def build_benchmark_equity(
    prices,
    calendar,
    initial_capital,
):

    aligned, baseline = align_prices(
        prices, calendar
    )

    equity = (
        aligned / baseline
    ) * initial_capital

    return equity


# ==========================================
# CREATE BUY-AND-HOLD PORTFOLIO
# ==========================================

def build_buy_and_hold(
    stock_prices,
    calendar,
    initial_capital,
):

    if not stock_prices:
        raise ValueError(
            "No stocks for buy-and-hold."
        )

    allocation = (
        initial_capital / len(stock_prices)
    )

    stock_equities = {}

    for ticker, prices in stock_prices.items():

        stock_equities[ticker] = (
            build_benchmark_equity(
                prices,
                calendar,
                allocation,
            )
        )

    stock_equities = pd.DataFrame(
        stock_equities
    )

    return stock_equities.sum(axis=1)


# ==========================================
# DAILY RETURNS
# ==========================================

def calculate_returns(
    equity,
    initial_capital,
):

    values = np.asarray(
        equity, dtype=float
    )

    if not np.isfinite(values).all() or (
        values <= 0
    ).any():
        raise ValueError(
            "Invalid equity series."
        )

    previous = np.r_[
        initial_capital, values[:-1]
    ]

    return values / previous - 1


# ==========================================
# PERFORMANCE METRICS
# ==========================================

def calculate_performance(
    equity,
    initial_capital,
):

    equity = np.asarray(
        equity, dtype=float
    )

    returns = calculate_returns(
        equity, initial_capital
    )

    peaks = np.maximum.accumulate(
        np.r_[initial_capital, equity]
    )[1:]

    drawdown = equity / peaks - 1

    daily_rf = (
        (1 + RISK_FREE_RATE)
        ** (1 / TRADING_DAYS) - 1
    )

    volatility = (
        np.std(returns, ddof=1)
        if len(returns) > 1 else 0.0
    )

    sharpe = (
        np.mean(returns - daily_rf)
        / volatility
        * np.sqrt(TRADING_DAYS)
        if volatility > 1e-12 else None
    )

    return {
        "initial_capital":
            float(initial_capital),

        "final_equity":
            float(equity[-1]),

        "total_return_pct":
            float(
                (equity[-1] / initial_capital - 1)
                * 100
            ),

        "annualized_volatility_pct":
            float(
                volatility
                * np.sqrt(TRADING_DAYS)
                * 100
            ),

        "maximum_drawdown_pct":
            float(abs(drawdown.min()) * 100),

        "sharpe_ratio":
            float(sharpe)
            if sharpe is not None else None,
    }


# ==========================================
# ALPHA, BETA AND TRACKING ERROR
# ==========================================

def calculate_relative_metrics(
    strategy_returns,
    benchmark_returns,
):

    strategy = np.asarray(
        strategy_returns, dtype=float
    )

    benchmark = np.asarray(
        benchmark_returns, dtype=float
    )

    if len(strategy) != len(benchmark):
        raise ValueError(
            "Return series length mismatch."
        )

    if len(strategy) < 2:
        raise ValueError(
            "Insufficient return history."
        )

    if not (
        np.isfinite(strategy).all()
        and np.isfinite(benchmark).all()
    ):
        raise ValueError(
            "Non-finite return values."
        )

    daily_rf = (
        (1 + RISK_FREE_RATE)
        ** (1 / TRADING_DAYS) - 1
    )

    strategy_excess = strategy - daily_rf

    benchmark_excess = benchmark - daily_rf

    benchmark_variance = np.var(
        benchmark_excess, ddof=1
    )

    beta = None
    alpha = None
    correlation = None

    if benchmark_variance > 1e-12:

        covariance = np.cov(
            strategy_excess,
            benchmark_excess,
            ddof=1,
        )[0, 1]

        beta = covariance / benchmark_variance

        daily_alpha = (
            strategy_excess.mean()
            - beta * benchmark_excess.mean()
        )

        alpha = (
            daily_alpha * TRADING_DAYS
        )

    if (
        np.std(strategy) > 1e-12
        and np.std(benchmark) > 1e-12
    ):

        correlation = np.corrcoef(
            strategy, benchmark
        )[0, 1]

    active_returns = strategy - benchmark

    tracking_error = (
        np.std(active_returns, ddof=1)
        * np.sqrt(TRADING_DAYS)
    )

    information_ratio = (
        active_returns.mean()
        * TRADING_DAYS
        / tracking_error
        if tracking_error > 1e-12
        else None
    )

    total_strategy_return = (
        np.prod(1 + strategy) - 1
    )

    total_benchmark_return = (
        np.prod(1 + benchmark) - 1
    )

    return {

        "annualized_alpha_pct":
            float(alpha * 100)
            if alpha is not None else None,

        "beta":
            float(beta)
            if beta is not None else None,

        "correlation":
            float(correlation)
            if correlation is not None else None,

        "tracking_error_pct":
            float(tracking_error * 100),

        "information_ratio":
            float(information_ratio)
            if information_ratio is not None
            else None,

        "total_excess_return_pct_points":
            float(
                (
                    total_strategy_return
                    - total_benchmark_return
                ) * 100
            ),
    }


# ==========================================
# GENERATE COMPARISON CHARTS
# ==========================================

def generate_charts(
    comparison,
    performance,
    initial_capital,
):

    # Comparative equity curve

    plt.figure(figsize=(13, 7))

    for column, label in [
        ("Strategy_Equity", "ML Strategy"),
        ("Nifty_Equity", "NIFTY 50"),
        ("Buy_Hold_Equity", "Buy and Hold"),
    ]:

        plt.plot(
            comparison["Date"],
            comparison[column],
            label=label,
        )

    plt.axhline(
        initial_capital,
        linestyle="--",
        label="Initial Capital",
    )

    plt.title("Strategy vs Market Benchmarks")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value (INR)")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "benchmark_equity_curve.png",
        dpi=200,
    )

    plt.close()

    # Cumulative returns

    plt.figure(figsize=(13, 7))

    for column, label in [
        ("Strategy_Equity", "ML Strategy"),
        ("Nifty_Equity", "NIFTY 50"),
        ("Buy_Hold_Equity", "Buy and Hold"),
    ]:

        cumulative = (
            comparison[column]
            / initial_capital - 1
        ) * 100

        plt.plot(
            comparison["Date"],
            cumulative,
            label=label,
        )

    plt.axhline(0, linestyle="--")

    plt.title("Cumulative Return Comparison")
    plt.xlabel("Date")
    plt.ylabel("Return (%)")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "benchmark_returns.png",
        dpi=200,
    )

    plt.close()

    # Total return comparison

    plt.figure(figsize=(10, 6))

    plt.bar(
        performance["Strategy"],
        performance["total_return_pct"],
    )

    plt.axhline(0, linestyle="--")

    plt.title("Total Return Comparison")
    plt.ylabel("Return (%)")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "benchmark_performance.png",
        dpi=200,
    )

    plt.close()


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    logger.info("PHASE D6 STARTED")

    portfolio, tickers, initial_capital = (
        load_strategy()
    )

    calendar = pd.DatetimeIndex(
        portfolio["Date"]
    )

    start = calendar.min() - pd.Timedelta(
        days=15
    )

    end = calendar.max() + pd.Timedelta(
        days=1
    )

    nifty_prices = download_prices(
        BENCHMARK, start, end
    )

    stock_prices = {}

    for ticker in tickers:

        stock_prices[ticker] = download_prices(
            ticker, start, end
        )

    nifty_equity = build_benchmark_equity(
        nifty_prices,
        calendar,
        initial_capital,
    )

    buy_hold_equity = build_buy_and_hold(
        stock_prices,
        calendar,
        initial_capital,
    )

    comparison = pd.DataFrame({

        "Date":
            calendar,

        "Strategy_Equity":
            portfolio["Equity"].to_numpy(),

        "Nifty_Equity":
            nifty_equity.to_numpy(),

        "Buy_Hold_Equity":
            buy_hold_equity.to_numpy(),
    })

    for name in [
        "Strategy", "Nifty", "Buy_Hold"
    ]:

        comparison[f"{name}_Return"] = (
            calculate_returns(
                comparison[f"{name}_Equity"],
                initial_capital,
            )
        )

    performance = []

    for column, label in [
        ("Strategy_Equity", "ML Strategy"),
        ("Nifty_Equity", "NIFTY 50"),
        ("Buy_Hold_Equity", "Buy and Hold"),
    ]:

        metrics = calculate_performance(
            comparison[column],
            initial_capital,
        )

        metrics["Strategy"] = label

        performance.append(metrics)

    performance = pd.DataFrame(
        performance
    )

    relative_nifty = calculate_relative_metrics(
        comparison["Strategy_Return"],
        comparison["Nifty_Return"],
    )

    relative_buy_hold = (
        calculate_relative_metrics(
            comparison["Strategy_Return"],
            comparison["Buy_Hold_Return"],
        )
    )

    report = {

        "benchmark": BENCHMARK,

        "stocks": tickers,

        "initial_capital": initial_capital,

        "start_date":
            str(calendar.min().date()),

        "end_date":
            str(calendar.max().date()),

        "trading_sessions": len(calendar),

        "strategy_vs_nifty":
            relative_nifty,

        "strategy_vs_buy_and_hold":
            relative_buy_hold,

        "risk_free_rate_pct":
            RISK_FREE_RATE * 100,

        "benchmark_transaction_costs_included":
            False,

        "benchmark_fractional_shares":
            True,

        "benchmark_initial_valuation":
            "Previous trading session close",

        "buy_and_hold_allocation":
            "Equal initial capital per stock",

        "stock_prices":
            "Yahoo Finance adjusted close",

        "nifty_benchmark_type":
            "Price index, not total return index",

        "previously_evaluated_test_data":
            True,

        "short_history_warning":
            len(calendar) < TRADING_DAYS,
    }

    comparison.to_csv(
        REPORT_DIR / "benchmark_daily_equity.csv",
        index=False,
    )

    performance.to_csv(
        REPORT_DIR / "benchmark_comparison.csv",
        index=False,
    )

    with open(
        REPORT_DIR / "benchmark_summary.json",
        "w",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    generate_charts(
        comparison,
        performance,
        initial_capital,
    )

    print("\nBENCHMARK PERFORMANCE")
    print("=" * 60)

    print(
        performance.to_string(index=False)
    )

    print("\nRELATIVE PERFORMANCE")

    print(json.dumps(report, indent=4))

    logger.info(
        "PHASE D6 COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
