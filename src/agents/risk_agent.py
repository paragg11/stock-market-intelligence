
import argparse
import json
import logging
import math

import numpy as np
import pandas as pd

from .base_agent import BaseAgent
from .agent_state import AgentState
from .data_agent import DataAgent


logger = logging.getLogger(__name__)


class RiskAgent(BaseAgent):

    TRADING_DAYS = 252
    MIN_RECORDS = 60
    RISK_FREE_RATE = 0.06
    CONFIDENCE_LEVEL = 0.95

    def __init__(self):

        super().__init__(
            name="risk_agent",
            description=(
                "Evaluates historical market risk, "
                "volatility and downside exposure."
            ),
        )

    # ======================================
    # SAFE NUMBER CONVERSION
    # ======================================

    @staticmethod
    def safe_number(value):

        try:

            value = float(value)

            if not math.isfinite(value):
                return None

            return round(value, 4)

        except (TypeError, ValueError):

            return None

    # ======================================
    # PREPARE HISTORICAL DATA
    # ======================================

    def prepare_data(self, records):

        df = pd.DataFrame(records)

        required = {"Date", "Close"}

        if not required.issubset(df.columns):

            raise ValueError(
                "Date and Close columns are required."
            )

        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="raise",
        )

        if df["Date"].isna().any():

            raise ValueError("Invalid historical dates.")

        df = df.sort_values("Date")

        if df["Date"].duplicated().any():

            raise ValueError(
                "Duplicate historical dates."
            )

        df["Close"] = pd.to_numeric(
            df["Close"],
            errors="coerce",
        )

        price_column = "Close"

        if "Adj Close" in df.columns:

            adjusted = pd.to_numeric(
                df["Adj Close"],
                errors="coerce",
            )

            if (
                np.isfinite(adjusted).all()
                and (adjusted > 0).all()
            ):

                df["Adj Close"] = adjusted

                price_column = "Adj Close"

        prices = df[price_column]

        if (
            not np.isfinite(prices).all()
            or (prices <= 0).any()
        ):

            raise ValueError(
                "Invalid historical prices."
            )

        if len(df) < self.MIN_RECORDS:

            raise ValueError(
                f"At least {self.MIN_RECORDS} "
                "historical records are required."
            )

        df = df.reset_index(drop=True)

        df["Risk_Price"] = df[price_column]

        return df, price_column

    # ======================================
    # CALCULATE DAILY RETURNS
    # ======================================

    @staticmethod
    def calculate_returns(prices):

        returns = prices.pct_change(
            fill_method=None
        ).dropna()

        if not np.isfinite(returns).all():

            raise ValueError(
                "Invalid calculated returns."
            )

        return returns

    # ======================================
    # ANNUALIZED VOLATILITY
    # ======================================

    def calculate_volatility(self, returns):

        return (
            returns.std(ddof=1)
            * np.sqrt(self.TRADING_DAYS)
        )

    # ======================================
    # MAXIMUM DRAWDOWN
    # ======================================

    @staticmethod
    def calculate_drawdown(prices):

        running_peak = prices.cummax()

        drawdown = (
            prices / running_peak - 1
        )

        maximum_drawdown = max(
            0.0,
            -float(drawdown.min()),
        )

        return maximum_drawdown, drawdown

    # ======================================
    # VALUE AT RISK
    # ======================================

    def calculate_var(self, returns):

        quantile = returns.quantile(
            1 - self.CONFIDENCE_LEVEL
        )

        return max(0.0, -float(quantile))

    # ======================================
    # CONDITIONAL VALUE AT RISK
    # ======================================

    def calculate_cvar(self, returns):

        quantile = returns.quantile(
            1 - self.CONFIDENCE_LEVEL
        )

        tail_returns = returns[
            returns <= quantile
        ]

        if tail_returns.empty:

            return None

        return max(
            0.0,
            -float(tail_returns.mean()),
        )

    # ======================================
    # SHARPE RATIO
    # ======================================

    def calculate_sharpe(self, returns):

        daily_rf = (
            (1 + self.RISK_FREE_RATE)
            ** (1 / self.TRADING_DAYS)
            - 1
        )

        excess_returns = returns - daily_rf

        volatility = returns.std(ddof=1)

        if volatility <= 1e-12:

            return None

        return (
            excess_returns.mean()
            / volatility
            * np.sqrt(self.TRADING_DAYS)
        )

    # ======================================
    # SORTINO RATIO
    # ======================================

    def calculate_sortino(self, returns):

        daily_rf = (
            (1 + self.RISK_FREE_RATE)
            ** (1 / self.TRADING_DAYS)
            - 1
        )

        excess_returns = returns - daily_rf

        downside = excess_returns.clip(upper=0)

        downside_deviation = np.sqrt(
            np.mean(downside ** 2)
        )

        if downside_deviation <= 1e-12:

            return None

        return (
            excess_returns.mean()
            / downside_deviation
            * np.sqrt(self.TRADING_DAYS)
        )

    # ======================================
    # HISTORICAL RISK CLASSIFICATION
    # ======================================

    @staticmethod
    def classify_risk(
        volatility_pct,
        drawdown_pct,
        var_pct,
    ):

        scores = {}

        scores["volatility"] = (
            2 if volatility_pct >= 35
            else 1 if volatility_pct >= 20
            else 0
        )

        scores["drawdown"] = (
            2 if drawdown_pct >= 25
            else 1 if drawdown_pct >= 10
            else 0
        )

        scores["daily_var"] = (
            2 if var_pct >= 3
            else 1 if var_pct >= 1.5
            else 0
        )

        # Use the highest individual risk category.
        # A severe risk metric cannot be hidden
        # by averaging it with lower-risk metrics.

        highest = max(scores.values())

        level = {
            0: "LOW",
            1: "MODERATE",
            2: "HIGH",
        }[highest]

        return {
            "risk_level": level,
            "component_scores": scores,
            "method": (
                "Maximum component risk classification"
            ),
            "investment_recommendation": None,
        }

    # ======================================
    # MAIN AGENT EXECUTION
    # ======================================

    def execute(self, state: AgentState):

        data = self.require_agent(
            state,
            "data_agent",
        )

        if data.get("ticker") != state.ticker:

            raise ValueError(
                "Data Agent ticker mismatch."
            )

        df, price_basis = self.prepare_data(
            data.get("historical_data", [])
        )

        prices = df["Risk_Price"]

        returns = self.calculate_returns(prices)

        volatility = self.calculate_volatility(
            returns
        )

        maximum_drawdown, drawdown = (
            self.calculate_drawdown(prices)
        )

        var = self.calculate_var(returns)

        cvar = self.calculate_cvar(returns)

        sharpe = self.calculate_sharpe(returns)

        sortino = self.calculate_sortino(returns)

        risk_assessment = self.classify_risk(
            volatility * 100,
            maximum_drawdown * 100,
            var * 100,
        )

        metrics = {

            "annualized_volatility_pct":
                self.safe_number(volatility * 100),

            "maximum_drawdown_pct":
                self.safe_number(
                    maximum_drawdown * 100
                ),

            "current_drawdown_pct":
                self.safe_number(
                    -drawdown.iloc[-1] * 100
                ),

            "var_95_daily_loss_pct":
                self.safe_number(var * 100),

            "cvar_95_daily_loss_pct":
                self.safe_number(
                    cvar * 100
                    if cvar is not None else None
                ),

            "sharpe_ratio":
                self.safe_number(sharpe),

            "sortino_ratio":
                self.safe_number(sortino),

            "average_daily_return_pct":
                self.safe_number(
                    returns.mean() * 100
                ),

            "best_daily_return_pct":
                self.safe_number(
                    returns.max() * 100
                ),

            "worst_daily_return_pct":
                self.safe_number(
                    returns.min() * 100
                ),

            "total_return_pct":
                self.safe_number(
                    (
                        prices.iloc[-1]
                        / prices.iloc[0] - 1
                    ) * 100
                ),
        }

        warnings = list(
            data.get("warnings", [])
        )

        warnings.extend([

            "Historical risk does not guarantee "
            "future risk levels.",

            "VaR is not a maximum possible loss.",

            "Risk classification thresholds "
            "are research heuristics.",

            "Latest daily candle finality "
            "is unverified.",

            "Trading calendar completeness "
            "has not been independently verified.",
        ])

        if price_basis == "Close":

            warnings.append(
                "Unadjusted prices may be affected "
                "by corporate actions."
            )

        if len(returns) < 252:

            warnings.append(
                "Limited historical observations "
                "may reduce risk estimate reliability."
            )

        if data.get("summary", {}).get(
            "potentially_stale"
        ):

            warnings.append(
                "Risk analysis uses potentially "
                "stale market data."
            )

        return {

            "ticker": state.ticker,

            "analysis_date":
                df["Date"].iloc[-1].strftime(
                    "%Y-%m-%d"
                ),

            "start_date":
                df["Date"].iloc[0].strftime(
                    "%Y-%m-%d"
                ),

            "historical_records": int(len(df)),

            "return_observations": int(len(returns)),

            "price_basis": price_basis,

            "data_source": data.get(
                "actual_source"
            ),

            "risk_metrics": metrics,

            "risk_assessment": risk_assessment,

            "assumptions": {

                "annualization_sessions":
                    self.TRADING_DAYS,

                "annual_risk_free_rate_pct":
                    self.RISK_FREE_RATE * 100,

                "confidence_level_pct":
                    self.CONFIDENCE_LEVEL * 100,

                "var_method":
                    "Historical quantile",

                "risk_horizon_sessions": 1,
            },

            "warnings": warnings,

            "research_only": True,

            "live_trading_approved": False,
        }


# ==========================================
# MANUAL EXECUTION
# ==========================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ticker",
        default="RELIANCE.NS",
    )

    parser.add_argument(
        "--period",
        default="2y",
    )

    parser.add_argument(
        "--source",
        choices=["auto", "online", "local"],
        default="auto",
    )

    args = parser.parse_args()

    state = AgentState(
        query=f"Risk analysis of {args.ticker}",
        ticker=args.ticker,
    )

    state.update_context(
        "period", args.period
    )

    state.update_context(
        "data_source", args.source
    )

    data_result = DataAgent().run(state)

    if data_result.status.value != "success":

        print(data_result.error)

        raise SystemExit(1)

    result = RiskAgent().run(state)

    if result.status.value != "success":

        print(result.error)

        raise SystemExit(1)

    print(json.dumps(
        result.data,
        indent=4,
        allow_nan=False,
    ))

    print(
        "\nPHASE E6 COMPLETED SUCCESSFULLY"
    )
