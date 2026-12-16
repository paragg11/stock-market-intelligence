
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "data/reports/backtesting"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRADING_DAYS = 252

RISK_FREE_RATE = 0.06

CONFIDENCE_LEVEL = 0.95

ROLLING_WINDOW = 30

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ==========================================
# LOAD BACKTEST DATA
# ==========================================

def load_data():

    portfolio = pd.read_csv(
        REPORT_DIR / "portfolio_daily_equity.csv"
    )

    trades = pd.read_csv(
        REPORT_DIR / "cost_adjusted_trades.csv"
    )

    with open(
        REPORT_DIR / "portfolio_summary.json"
    ) as file:

        summary = json.load(file)

    portfolio["Date"] = pd.to_datetime(
        portfolio["Date"],
        errors="raise",
    )

    portfolio = portfolio.sort_values(
        "Date"
    ).reset_index(drop=True)

    if portfolio.empty:

        raise ValueError(
            "Portfolio data is empty."
        )

    if portfolio["Date"].duplicated().any():

        raise ValueError(
            "Duplicate portfolio dates."
        )

    logger.info(
        "Loaded %s trading sessions and %s trades",
        len(portfolio),
        len(trades),
    )

    return portfolio, trades, summary


# ==========================================
# SAFE DIVISION
# ==========================================

def safe_divide(numerator, denominator):

    if not np.isfinite(numerator):
        return None

    if not np.isfinite(denominator):
        return None

    if denominator <= 1e-12:
        return None

    return float(numerator / denominator)


# ==========================================
# VALIDATE PORTFOLIO DATA
# ==========================================

def validate_data(
    portfolio,
    trades,
    initial_capital,
):

    if (
        not np.isfinite(initial_capital)
        or initial_capital <= 0
    ):

        raise ValueError(
            "Invalid initial capital."
        )

    required = {
        "Date",
        "Equity",
        "Daily_Return",
    }

    missing = required - set(
        portfolio.columns
    )

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    if portfolio.empty:

        raise ValueError(
            "Empty portfolio."
        )

    equity = portfolio["Equity"].to_numpy(
        dtype=float
    )

    returns = portfolio["Daily_Return"].to_numpy(
        dtype=float
    )

    if not np.isfinite(equity).all():

        raise ValueError(
            "Invalid equity values."
        )

    if not np.isfinite(returns).all():

        raise ValueError(
            "Invalid return values."
        )

    if (equity <= 0).any():

        raise ValueError(
            "Non-positive portfolio equity."
        )

    previous = np.r_[
        initial_capital,
        equity[:-1],
    ]

    expected_returns = (
        equity / previous - 1
    )

    if not np.allclose(
        returns,
        expected_returns,
    ):

        raise ValueError(
            "Daily returns do not reconcile."
        )

    if "Profit_Loss" not in trades.columns:

        raise ValueError(
            "Missing trade profit/loss column."
        )

    if not np.isfinite(
        trades["Profit_Loss"].to_numpy(
            dtype=float
        )
    ).all():

        raise ValueError(
            "Invalid trade profit/loss values."
        )

    if not np.isclose(
        trades["Profit_Loss"].sum(),
        equity[-1] - initial_capital,
    ):

        raise ValueError(
            "Trade and portfolio P&L mismatch."
        )


# ==========================================
# CALCULATE DRAWDOWN
# ==========================================

def calculate_drawdown(
    equity,
    initial_capital,
):

    values = np.asarray(
        equity,
        dtype=float,
    )

    running_peak = np.maximum.accumulate(
        np.r_[initial_capital, values]
    )[1:]

    drawdown = (
        values / running_peak - 1
    )

    return pd.DataFrame({

        "Running_Peak": running_peak,

        "Drawdown": drawdown,

        "Drawdown_Pct": drawdown * 100,
    })


# ==========================================
# CALCULATE CAGR
# ==========================================

def calculate_cagr(
    initial_capital,
    final_equity,
    sessions,
):

    if (
        initial_capital <= 0
        or final_equity <= 0
        or sessions <= 0
    ):

        return None

    years = sessions / TRADING_DAYS

    return float(

        (final_equity / initial_capital)
        ** (1 / years) - 1
    )


# ==========================================
# CALCULATE SHARPE RATIO
# ==========================================

def calculate_sharpe(returns):

    returns = np.asarray(
        returns,
        dtype=float,
    )

    if len(returns) < 2:
        return None

    daily_rf = (

        (1 + RISK_FREE_RATE)
        ** (1 / TRADING_DAYS) - 1
    )

    excess_returns = returns - daily_rf

    volatility = np.std(
        excess_returns,
        ddof=1,
    )

    return safe_divide(

        np.mean(excess_returns)
        * np.sqrt(TRADING_DAYS),

        volatility,
    )


# ==========================================
# CALCULATE SORTINO RATIO
# ==========================================

def calculate_sortino(returns):

    returns = np.asarray(
        returns,
        dtype=float,
    )

    if len(returns) < 2:
        return None

    daily_rf = (

        (1 + RISK_FREE_RATE)
        ** (1 / TRADING_DAYS) - 1
    )

    excess_returns = returns - daily_rf

    downside_returns = np.minimum(
        excess_returns,
        0,
    )

    downside_deviation = np.sqrt(

        np.mean(downside_returns ** 2)
    )

    return safe_divide(

        np.mean(excess_returns)
        * np.sqrt(TRADING_DAYS),

        downside_deviation,
    )


# ==========================================
# HISTORICAL VAR AND CVAR
# ==========================================

def calculate_var_cvar(returns):

    returns = np.asarray(
        returns,
        dtype=float,
    )

    if len(returns) < 20:
        return None, None

    losses = -returns

    var = np.quantile(

        losses,

        CONFIDENCE_LEVEL,
    )

    # Average of the worst 5% of sessions,
    # using a rounded-up empirical tail size.

    tail_count = max(

        1,

        int(np.ceil(
            len(losses)
            * (1 - CONFIDENCE_LEVEL)
            - 1e-10
        )),
    )

    worst_losses = np.sort(
        losses
    )[-tail_count:]

    cvar = np.mean(worst_losses)

    return float(var), float(cvar)


# ==========================================
# TRADE PERFORMANCE METRICS
# ==========================================

def calculate_trade_metrics(trades):

    pnl = trades["Profit_Loss"].astype(
        float
    )

    winners = pnl[pnl > 0]

    losers = pnl[pnl < 0]

    total_trades = len(pnl)

    gross_wins = float(winners.sum())

    gross_losses = float(
        abs(losers.sum())
    )

    return {

        "total_trades":
            total_trades,

        "winning_trades":
            len(winners),

        "losing_trades":
            len(losers),

        "breakeven_trades":
            int((pnl == 0).sum()),

        "win_rate_pct": (

            len(winners) / total_trades * 100

            if total_trades else None
        ),

        "gross_winning_profit":
            gross_wins,

        "gross_losing_amount":
            gross_losses,

        "profit_factor":

            safe_divide(
                gross_wins,
                gross_losses,
            ),

        "average_trade_pnl": (

            float(pnl.mean())

            if total_trades else None
        ),

        "average_winning_trade": (

            float(winners.mean())

            if len(winners) else None
        ),

        "average_losing_trade": (

            float(losers.mean())

            if len(losers) else None
        ),

        "best_trade": (

            float(pnl.max())

            if total_trades else None
        ),

        "worst_trade": (

            float(pnl.min())

            if total_trades else None
        ),
    }


# ==========================================
# CALCULATE COMPLETE RISK METRICS
# ==========================================

def calculate_risk_metrics(
    portfolio,
    trades,
    initial_capital,
):

    validate_data(
        portfolio,
        trades,
        initial_capital,
    )

    portfolio = portfolio.copy().reset_index(
        drop=True
    )

    returns = portfolio["Daily_Return"].to_numpy(
        dtype=float
    )

    equity = portfolio["Equity"].to_numpy(
        dtype=float
    )

    sessions = len(portfolio)

    final_equity = float(equity[-1])

    total_return = (

        final_equity / initial_capital - 1
    )

    drawdown = calculate_drawdown(

        equity,

        initial_capital,
    )

    portfolio = pd.concat(

        [portfolio, drawdown],

        axis=1,
    )

    max_drawdown = float(

        abs(drawdown["Drawdown"].min())
    )

    cagr = calculate_cagr(

        initial_capital,

        final_equity,

        sessions,
    )

    annualized_volatility = (

        float(
            np.std(returns, ddof=1)
            * np.sqrt(TRADING_DAYS)
        )

        if sessions >= 2 else None
    )

    sharpe = calculate_sharpe(returns)

    sortino = calculate_sortino(returns)

    calmar = (

        safe_divide(cagr, max_drawdown)

        if cagr is not None else None
    )

    var, cvar = calculate_var_cvar(
        returns
    )

    portfolio["Rolling_Volatility_Pct"] = (

        portfolio["Daily_Return"]

        .rolling(ROLLING_WINDOW)

        .std()

        * np.sqrt(TRADING_DAYS)

        * 100
    )

    portfolio["Rolling_Sharpe"] = (

        portfolio["Daily_Return"]

        .rolling(ROLLING_WINDOW)

        .apply(

            lambda x: (
                np.nan
                if calculate_sharpe(x) is None
                else calculate_sharpe(x)
            ),

            raw=True,
        )
    )

    report = {

        "initial_capital":
            float(initial_capital),

        "final_equity":
            final_equity,

        "net_profit_loss":
            final_equity - initial_capital,

        "total_return_pct":
            total_return * 100,

        "trading_sessions":
            sessions,

        "cagr_pct": (

            cagr * 100

            if cagr is not None else None
        ),

        "annualized_volatility_pct": (

            annualized_volatility * 100

            if annualized_volatility is not None
            else None
        ),

        "sharpe_ratio":
            sharpe,

        "sortino_ratio":
            sortino,

        "calmar_ratio":
            calmar,

        "maximum_drawdown_pct":
            max_drawdown * 100,

        "var_95_daily_loss_pct": (

            var * 100

            if var is not None else None
        ),

        "cvar_95_daily_loss_pct": (

            cvar * 100

            if cvar is not None else None
        ),

        "best_daily_return_pct":
            float(np.max(returns) * 100),

        "worst_daily_return_pct":
            float(np.min(returns) * 100),

        "risk_free_rate_pct":
            RISK_FREE_RATE * 100,

        "annualization_sessions":
            TRADING_DAYS,

        "rolling_window":
            ROLLING_WINDOW,

        "confidence_level":
            CONFIDENCE_LEVEL,

        "short_history_warning":
            sessions < TRADING_DAYS,

        "previously_evaluated_test_data":
            True,

        "transaction_costs_included":
            True,
    }

    report.update(
        calculate_trade_metrics(trades)
    )

    return portfolio, report


# ==========================================
# GENERATE RISK VISUALIZATIONS
# ==========================================

def generate_charts(portfolio):

    # Drawdown chart

    plt.figure(figsize=(12, 6))

    plt.fill_between(

        portfolio["Date"],

        portfolio["Drawdown_Pct"],

        0,

        color="red",

        alpha=0.3,
    )

    plt.title("Portfolio Drawdown")

    plt.xlabel("Date")

    plt.ylabel("Drawdown (%)")

    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(

        REPORT_DIR / "portfolio_drawdown.png",

        dpi=200,
    )

    plt.close()

    # Daily return distribution

    plt.figure(figsize=(12, 6))

    plt.hist(

        portfolio["Daily_Return"] * 100,

        bins=30,

        edgecolor="black",

        alpha=0.7,
    )

    plt.axvline(

        0,

        linestyle="--",
    )

    plt.title("Daily Return Distribution")

    plt.xlabel("Daily Return (%)")

    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(

        REPORT_DIR / "daily_return_distribution.png",

        dpi=200,
    )

    plt.close()

    # Rolling volatility

    plt.figure(figsize=(12, 6))

    plt.plot(

        portfolio["Date"],

        portfolio["Rolling_Volatility_Pct"],
    )

    plt.title("30-Session Rolling Volatility")

    plt.xlabel("Date")

    plt.ylabel("Annualized Volatility (%)")

    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(

        REPORT_DIR / "rolling_volatility.png",

        dpi=200,
    )

    plt.close()

    # Rolling Sharpe ratio

    plt.figure(figsize=(12, 6))

    plt.plot(

        portfolio["Date"],

        portfolio["Rolling_Sharpe"],
    )

    plt.axhline(

        0,

        linestyle="--",
    )

    plt.title("30-Session Rolling Sharpe Ratio")

    plt.xlabel("Date")

    plt.ylabel("Sharpe Ratio")

    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(

        REPORT_DIR / "rolling_sharpe_ratio.png",

        dpi=200,
    )

    plt.close()


# ==========================================
# SAVE REPORTS
# ==========================================

def save_results(portfolio, report):

    portfolio.to_csv(

        REPORT_DIR / "portfolio_daily_risk.csv",

        index=False,
    )

    with open(

        REPORT_DIR / "risk_metrics_summary.json",

        "w",

    ) as file:

        json.dump(

            report,

            file,

            indent=4,

            allow_nan=False,
        )

    pd.DataFrame([report]).to_csv(

        REPORT_DIR / "risk_metrics_summary.csv",

        index=False,
    )

    print("\nFINANCIAL RISK AND PERFORMANCE")

    print("=" * 60)

    print(json.dumps(report, indent=4))

    logger.info(
        "Risk metrics reports saved."
    )


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    logger.info("PHASE D5 STARTED")

    portfolio, trades, summary = load_data()

    initial_capital = float(
        summary["initial_capital"]
    )

    portfolio, report = calculate_risk_metrics(

        portfolio,

        trades,

        initial_capital,
    )

    generate_charts(portfolio)

    save_results(portfolio, report)

    logger.info(
        "PHASE D5 COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
