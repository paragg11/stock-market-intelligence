
import argparse
import json
import logging

import numpy as np
import pandas as pd

from scipy.optimize import minimize

from .base_agent import BaseAgent
from .agent_state import AgentState
from .data_agent import DataAgent
from .risk_agent import RiskAgent


logger = logging.getLogger(__name__)


class PortfolioAgent(BaseAgent):

    TICKERS = [
        "HDFCBANK.NS",
        "ICICIBANK.NS",
        "INFY.NS",
        "RELIANCE.NS",
        "TCS.NS",
    ]

    TRADING_DAYS = 252
    RISK_FREE_RATE = 0.06
    MIN_RECORDS = 120
    MAX_WEIGHT = 0.40

    def __init__(self):

        super().__init__(
            name="portfolio_agent",
            description=(
                "Optimizes diversified portfolios "
                "using historical returns and covariance."
            ),
        )

    # Collect data and risk reports for each stock

    def collect_market_data(self, state):

        market_data = {}
        risk_reports = {}

        period = state.get_context("period", "2y")
        source = state.get_context("data_source", "auto")

        existing_data = state.get_agent_data("data_agent")
        existing_risk = state.get_agent_data("risk_agent")

        for ticker in self.TICKERS:

            child_state = AgentState(
                query=f"Portfolio analysis of {ticker}",
                ticker=ticker,
            )

            child_state.update_context("period", period)
            child_state.update_context("data_source", source)

            if (
                existing_data.get("ticker") == ticker
                and existing_data.get("requested_period") == period
                and existing_data.get("requested_source") == source
            ):
                child_state.add_result(
                    state.get_result("data_agent")
                )
                data = existing_data

            else:
                result = DataAgent().run(child_state)

                if result.status.value != "success":
                    raise RuntimeError(
                        f"Data collection failed for "
                        f"{ticker}: {result.error}"
                    )

                data = result.data

            market_data[ticker] = data

            if (
                data is existing_data
                and existing_risk.get("ticker") == ticker
                and existing_risk.get("analysis_date")
                == data.get("summary", {}).get("end_date")
            ):
                risk_reports[ticker] = existing_risk

            else:
                risk_result = RiskAgent().run(child_state)

                if risk_result.status.value == "success":
                    risk_reports[ticker] = risk_result.data
                else:
                    risk_reports[ticker] = {
                        "error": risk_result.error
                    }

        return market_data, risk_reports

    # Prepare aligned historical prices

    def prepare_prices(self, market_data):

        series_list = []
        price_basis = {}

        for ticker in self.TICKERS:

            if ticker not in market_data:
                raise ValueError(f"Missing data: {ticker}")

            data = market_data[ticker]

            if data.get("ticker") != ticker:
                raise ValueError(f"Ticker mismatch: {ticker}")

            df = pd.DataFrame(
                data.get("historical_data", [])
            )

            if not {"Date", "Close"}.issubset(df.columns):
                raise ValueError(
                    f"Missing historical columns: {ticker}"
                )

            df["Date"] = pd.to_datetime(
                df["Date"], errors="raise"
            )

            if df["Date"].isna().any():
                raise ValueError(f"Invalid dates: {ticker}")

            if df["Date"].duplicated().any():
                raise ValueError(
                    f"Duplicate dates: {ticker}"
                )

            df = df.sort_values("Date")

            column = "Close"

            if "Adj Close" in df.columns:

                adjusted = pd.to_numeric(
                    df["Adj Close"], errors="coerce"
                )

                if (
                    np.isfinite(adjusted).all()
                    and (adjusted > 0).all()
                ):
                    df["Adj Close"] = adjusted
                    column = "Adj Close"

            prices = pd.to_numeric(
                df[column], errors="coerce"
            )

            if (
                not np.isfinite(prices).all()
                or (prices <= 0).any()
            ):
                raise ValueError(
                    f"Invalid prices: {ticker}"
                )

            series = pd.Series(
                prices.to_numpy(dtype=float),
                index=pd.DatetimeIndex(df["Date"]),
                name=ticker,
            )

            series_list.append(series)
            price_basis[ticker] = column

        # Keep dates available for every stock.
        # Do not forward-fill missing stock prices.

        prices = pd.concat(
            series_list, axis=1, join="inner"
        ).sort_index()

        if len(prices) < self.MIN_RECORDS:
            raise ValueError(
                "Insufficient common historical records."
            )

        return prices, price_basis

    # Calculate aligned returns and covariance

    def calculate_statistics(self, prices):

        returns = prices.pct_change(
            fill_method=None
        ).dropna()

        if not np.isfinite(
            returns.to_numpy()
        ).all():
            raise ValueError("Invalid portfolio returns.")

        expected_returns = (
            returns.mean() * self.TRADING_DAYS
        )

        covariance = (
            returns.cov() * self.TRADING_DAYS
        )

        correlation = returns.corr()

        if not np.isfinite(
            covariance.to_numpy()
        ).all():
            raise ValueError("Invalid covariance matrix.")

        return (
            returns,
            expected_returns,
            covariance,
            correlation,
        )

    # Calculate portfolio performance

    def portfolio_metrics(
        self, weights, expected_returns, covariance
    ):

        weights = np.asarray(weights, dtype=float)
        mu = np.asarray(expected_returns, dtype=float)
        cov = np.asarray(covariance, dtype=float)

        portfolio_return = float(weights @ mu)

        variance = float(weights @ cov @ weights)

        if variance < -1e-10:
            raise ValueError("Negative portfolio variance.")

        volatility = float(
            np.sqrt(max(variance, 0.0))
        )

        sharpe = (
            (portfolio_return - self.RISK_FREE_RATE)
            / volatility
            if volatility > 1e-10
            else None
        )

        return {
            "estimated_annual_return_pct":
                round(portfolio_return * 100, 4),
            "estimated_annual_volatility_pct":
                round(volatility * 100, 4),
            "estimated_sharpe_ratio":
                round(sharpe, 4)
                if sharpe is not None else None,
        }

    # Validate optimized weights

    def validate_weights(self, weights):

        weights = np.asarray(weights, dtype=float)

        if weights.shape != (len(self.TICKERS),):
            raise ValueError("Incorrect weight dimensions.")

        if not np.isfinite(weights).all():
            raise ValueError("Non-finite weights.")

        if not np.isclose(
            weights.sum(), 1.0, atol=1e-6
        ):
            raise ValueError("Weights must sum to one.")

        if (weights < -1e-8).any():
            raise ValueError("Short selling is not allowed.")

        if (weights > self.MAX_WEIGHT + 1e-8).any():
            raise ValueError("Maximum weight exceeded.")

        return weights

    # Minimum variance and maximum Sharpe optimization

    def optimize(
        self, expected_returns, covariance, objective
    ):

        mu = np.asarray(expected_returns, dtype=float)
        cov = np.asarray(covariance, dtype=float)

        n = len(self.TICKERS)

        initial_weights = np.full(n, 1 / n)

        bounds = [(0, self.MAX_WEIGHT)] * n

        constraints = [{
            "type": "eq",
            "fun": lambda w: np.sum(w) - 1,
        }]

        def variance(w):
            return float(w @ cov @ w)

        def negative_sharpe(w):

            volatility = np.sqrt(
                max(variance(w), 0.0)
            )

            if volatility <= 1e-10:
                return 1e6

            return -float(
                (w @ mu - self.RISK_FREE_RATE)
                / volatility
            )

        if objective == "minimum_variance":
            function = variance

        elif objective == "maximum_sharpe":

            if np.max(np.diag(cov)) <= 1e-12:
                raise ValueError(
                    "Maximum Sharpe undefined "
                    "for zero-variance data."
                )

            function = negative_sharpe

        else:
            raise ValueError("Unsupported objective.")

        result = minimize(
            function,
            initial_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={
                "maxiter": 1000,
                "ftol": 1e-12,
            },
        )

        if not result.success:
            raise RuntimeError(
                f"Optimization failed: {result.message}"
            )

        weights = self.validate_weights(result.x)

        if objective == "maximum_sharpe":
            if variance(weights) <= 1e-20:
                raise ValueError(
                    "Optimized Sharpe ratio is undefined."
                )

        return weights

    # Create allocation report

    def build_allocation(
        self, weights, expected_returns,
        covariance, capital
    ):

        weights = self.validate_weights(weights)

        allocation = {}

        for ticker, weight in zip(self.TICKERS, weights):

            allocation[ticker] = {
                "weight_pct": round(float(weight) * 100, 6),
                "allocated_amount": round(
                    float(weight) * capital, 2
                ),
            }

        return {
            "allocation": allocation,
            "metrics": self.portfolio_metrics(
                weights, expected_returns, covariance
            ),
            "total_weight_pct": round(
                float(weights.sum()) * 100, 6
            ),
            "investment_capital": capital,
        }

    # Convert matrices to JSON-safe dictionaries

    @staticmethod
    def serialize_matrix(matrix):

        return json.loads(
            matrix.to_json(
                orient="index",
                double_precision=8,
            )
        )

    # Main agent execution

    def execute(self, state):

        capital = float(
            state.get_context(
                "investment_capital", 500000
            )
        )

        if not np.isfinite(capital) or capital <= 0:
            raise ValueError("Invalid investment capital.")

        market_data, risk_reports = (
            self.collect_market_data(state)
        )

        prices, price_basis = self.prepare_prices(
            market_data
        )

        returns, mu, covariance, correlation = (
            self.calculate_statistics(prices)
        )

        equal_weights = np.full(
            len(self.TICKERS),
            1 / len(self.TICKERS),
        )

        minimum_weights = self.optimize(
            mu, covariance, "minimum_variance"
        )

        strategies = {
            "equal_weight": self.build_allocation(
                equal_weights, mu, covariance, capital
            ),
            "minimum_variance": self.build_allocation(
                minimum_weights, mu, covariance, capital
            ),
        }

        warnings = [
            "Historical estimates are not forecasts.",
            "Optimization uses the same historical "
            "sample for estimation and evaluation.",
            "Maximum Sharpe optimization is sensitive "
            "to expected return estimates.",
            "Transaction costs, taxes and rebalancing "
            "costs are excluded.",
            "Fractional allocations are theoretical.",
            "Common-date returns may span missing sessions.",
            "Latest daily bar finality is unverified.",
            "Optimization results are research-only.",
        ]

        try:
            sharpe_weights = self.optimize(
                mu, covariance, "maximum_sharpe"
            )

            strategies["maximum_sharpe"] = (
                self.build_allocation(
                    sharpe_weights,
                    mu,
                    covariance,
                    capital,
                )
            )

        except (ValueError, RuntimeError) as exc:

            strategies["maximum_sharpe"] = {
                "status": "unavailable",
                "error": str(exc),
            }

            warnings.append(
                "Maximum Sharpe optimization unavailable."
            )

        if "Close" in price_basis.values():
            warnings.append(
                "Some stocks use unadjusted prices; "
                "corporate actions may distort estimates."
            )

        for ticker, data in market_data.items():

            if data.get("summary", {}).get(
                "potentially_stale"
            ):
                warnings.append(
                    f"Potentially stale data: {ticker}"
                )

            for warning in data.get("warnings", []):
                warnings.append(f"{ticker}: {warning}")

            if "error" in risk_reports.get(ticker, {}):
                warnings.append(
                    f"Risk Agent unavailable: {ticker}"
                )

        stock_returns = {
            ticker: round(float(value) * 100, 4)
            for ticker, value in mu.items()
        }

        return {
            "ticker": state.ticker,
            "stocks": self.TICKERS.copy(),
            "start_date":
                prices.index[0].strftime("%Y-%m-%d"),
            "end_date":
                prices.index[-1].strftime("%Y-%m-%d"),
            "historical_records": int(len(prices)),
            "return_observations": int(len(returns)),
            "investment_capital": capital,
            "price_basis": price_basis,
            "stock_annual_return_estimates_pct":
                stock_returns,
            "correlation_matrix":
                self.serialize_matrix(correlation),
            "annualized_covariance_matrix":
                self.serialize_matrix(covariance),
            "stock_risk_reports": risk_reports,
            "portfolio_strategies": strategies,
            "assumptions": {
                "risk_free_rate_pct":
                    self.RISK_FREE_RATE * 100,
                "annualization_sessions":
                    self.TRADING_DAYS,
                "maximum_stock_weight_pct":
                    self.MAX_WEIGHT * 100,
                "short_selling_allowed": False,
                "fully_invested": True,
                "optimizer": "SLSQP",
            },
            "warnings": warnings,
            "research_only": True,
            "live_trading_approved": False,
        }


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--capital", type=float, default=500000
    )

    parser.add_argument(
        "--period", default="2y"
    )

    parser.add_argument(
        "--source",
        choices=["auto", "online", "local"],
        default="auto",
    )

    args = parser.parse_args()

    state = AgentState(
        query="Optimize five-stock NSE portfolio",
        ticker="RELIANCE.NS",
    )

    state.update_context(
        "investment_capital", args.capital
    )

    state.update_context("period", args.period)
    state.update_context("data_source", args.source)

    result = PortfolioAgent().run(state)

    if result.status.value != "success":
        print(result.error)
        raise SystemExit(1)

    print(json.dumps(
        result.data, indent=4, allow_nan=False
    ))

    print("\nPHASE E7 COMPLETED SUCCESSFULLY")
