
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


class TechnicalAgent(BaseAgent):

    MIN_RECORDS = 50

    def __init__(self):

        super().__init__(
            name="technical_agent",
            description=(
                "Calculates technical indicators, "
                "market trends and momentum signals."
            ),
        )

    # ======================================
    # SAFE NUMBER CONVERSION
    # ======================================

    @staticmethod
    def safe_number(value, decimals=4):

        try:

            value = float(value)

            if not math.isfinite(value):
                return None

            return round(value, decimals)

        except (TypeError, ValueError):

            return None

    # ======================================
    # PREPARE HISTORICAL DATA
    # ======================================

    def prepare_data(self, records):

        df = pd.DataFrame(records)

        required = {
            "Date",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
        }

        missing = required - set(df.columns)

        if missing:

            raise ValueError(
                f"Missing columns: {missing}"
            )

        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="coerce",
            utc=True,
        ).dt.tz_convert(None).dt.normalize()

        columns = [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
        ]

        for column in columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

        df = df.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        df = df.dropna(
            subset=["Date"] + columns
        )

        df = df.sort_values("Date")

        df = df.drop_duplicates(
            subset=["Date"],
            keep="last",
        )

        valid = (
            (df["Open"] > 0)
            & (df["High"] > 0)
            & (df["Low"] > 0)
            & (df["Close"] > 0)
            & (df["Volume"] >= 0)
            & (df["High"] >= df["Open"])
            & (df["High"] >= df["Close"])
            & (df["High"] >= df["Low"])
            & (df["Low"] <= df["Open"])
            & (df["Low"] <= df["Close"])
        )

        df = df.loc[valid].copy()

        df = df.reset_index(drop=True)

        if len(df) < self.MIN_RECORDS:

            raise ValueError(
                f"At least {self.MIN_RECORDS} "
                "valid historical records are required."
            )

        return df

    # ======================================
    # WILDER SMOOTHING
    # ======================================

    @staticmethod
    def wilder_average(series, period=14):

        series = series.astype(float)

        output = pd.Series(
            np.nan,
            index=series.index,
            dtype=float,
        )

        valid_positions = np.flatnonzero(
            series.notna().to_numpy()
        )

        if len(valid_positions) < period:

            return output

        first = valid_positions[0]

        seed_end = first + period - 1

        if seed_end >= len(series):

            return output

        seed = series.iloc[first:seed_end + 1]

        if seed.isna().any():

            return output

        output.iloc[seed_end] = seed.mean()

        for i in range(seed_end + 1, len(series)):

            previous = output.iloc[i - 1]

            current = series.iloc[i]

            if pd.isna(current):

                continue

            output.iloc[i] = (
                previous * (period - 1) + current
            ) / period

        return output

    # ======================================
    # RELATIVE STRENGTH INDEX
    # ======================================

    def calculate_rsi(self, prices, period=14):

        delta = prices.diff()

        gains = delta.clip(lower=0)

        losses = -delta.clip(upper=0)

        average_gain = self.wilder_average(
            gains, period
        )

        average_loss = self.wilder_average(
            losses, period
        )

        rs = average_gain / average_loss.replace(
            0, np.nan
        )

        rsi = 100 - (100 / (1 + rs))

        rsi = rsi.mask(
            (average_loss == 0)
            & (average_gain > 0),
            100,
        )

        rsi = rsi.mask(
            (average_gain == 0)
            & (average_loss > 0),
            0,
        )

        rsi = rsi.mask(
            (average_gain == 0)
            & (average_loss == 0),
            50,
        )

        return rsi

    # ======================================
    # CALCULATE TECHNICAL INDICATORS
    # ======================================

    def calculate_indicators(self, df):

        df = df.copy()

        close = df["Close"]

        # Simple moving averages

        for period in [20, 50, 200]:

            df[f"SMA_{period}"] = (
                close.rolling(period).mean()
            )

        # Exponential moving averages

        df["EMA_12"] = close.ewm(
            span=12,
            adjust=False,
            min_periods=12,
        ).mean()

        df["EMA_26"] = close.ewm(
            span=26,
            adjust=False,
            min_periods=26,
        ).mean()

        # RSI

        df["RSI_14"] = self.calculate_rsi(
            close, 14
        )

        # MACD

        df["MACD"] = (
            df["EMA_12"] - df["EMA_26"]
        )

        df["MACD_Signal"] = df["MACD"].ewm(
            span=9,
            adjust=False,
            min_periods=9,
        ).mean()

        df["MACD_Histogram"] = (
            df["MACD"] - df["MACD_Signal"]
        )

        # Bollinger Bands

        rolling_std = close.rolling(20).std(
            ddof=0
        )

        df["BB_Middle"] = df["SMA_20"]

        df["BB_Upper"] = (
            df["BB_Middle"] + 2 * rolling_std
        )

        df["BB_Lower"] = (
            df["BB_Middle"] - 2 * rolling_std
        )

        df["BB_Width_Pct"] = (
            (df["BB_Upper"] - df["BB_Lower"])
            / df["BB_Middle"] * 100
        )

        # Average True Range

        previous_close = close.shift(1)

        true_range = pd.concat(
            [
                df["High"] - df["Low"],
                (df["High"] - previous_close).abs(),
                (df["Low"] - previous_close).abs(),
            ],
            axis=1,
        ).max(axis=1)

        df["ATR_14"] = self.wilder_average(
            true_range, 14
        )

        df["ATR_Pct"] = (
            df["ATR_14"] / close * 100
        )

        # Relative volume against previous 20 bars

        df["Volume_SMA_20"] = (
            df["Volume"]
            .shift(1)
            .rolling(20)
            .mean()
        )

        df["Relative_Volume"] = (
            df["Volume"]
            / df["Volume_SMA_20"].replace(
                0, np.nan
            )
        )

        # Rate of change

        df["ROC_10"] = (
            close.pct_change(10) * 100
        )

        # Previous 20-session price levels
        # Excludes the current candle.

        df["Support_20"] = (
            df["Low"]
            .shift(1)
            .rolling(20)
            .min()
        )

        df["Resistance_20"] = (
            df["High"]
            .shift(1)
            .rolling(20)
            .max()
        )

        return df

    # ======================================
    # EXTRACT LATEST INDICATORS
    # ======================================

    def extract_latest_indicators(self, df):

        latest = df.iloc[-1]

        columns = [
            "Close",
            "Volume",
            "SMA_20",
            "SMA_50",
            "SMA_200",
            "EMA_12",
            "EMA_26",
            "RSI_14",
            "MACD",
            "MACD_Signal",
            "MACD_Histogram",
            "BB_Middle",
            "BB_Upper",
            "BB_Lower",
            "BB_Width_Pct",
            "ATR_14",
            "ATR_Pct",
            "Volume_SMA_20",
            "Relative_Volume",
            "ROC_10",
            "Support_20",
            "Resistance_20",
        ]

        return {
            column: self.safe_number(
                latest[column]
            )
            for column in columns
        }

    # ======================================
    # TREND ANALYSIS
    # ======================================

    def analyse_trend(self, indicators):

        close = indicators["Close"]

        sma20 = indicators["SMA_20"]

        sma50 = indicators["SMA_50"]

        sma200 = indicators["SMA_200"]

        def direction(reference):

            if reference is None:
                return "UNAVAILABLE"

            if close > reference:
                return "BULLISH"

            if close < reference:
                return "BEARISH"

            return "NEUTRAL"

        short_term = direction(sma20)

        medium_term = direction(sma50)

        long_term = direction(sma200)

        if (
            short_term == "BULLISH"
            and medium_term == "BULLISH"
            and long_term == "BULLISH"
        ):

            overall = "BULLISH"

        elif (
            short_term == "BEARISH"
            and medium_term == "BEARISH"
            and long_term == "BEARISH"
        ):

            overall = "BEARISH"

        elif long_term == "UNAVAILABLE":

            overall = "LONG_TERM_UNAVAILABLE"

        else:

            overall = "MIXED"

        return {
            "short_term": short_term,
            "medium_term": medium_term,
            "long_term": long_term,
            "overall_trend": overall,
        }

    # ======================================
    # MOMENTUM ANALYSIS
    # ======================================

    def analyse_momentum(self, indicators):

        rsi = indicators["RSI_14"]

        histogram = indicators["MACD_Histogram"]

        roc = indicators["ROC_10"]

        if rsi is None:

            rsi_status = "UNAVAILABLE"

        elif rsi >= 70:

            rsi_status = "OVERBOUGHT"

        elif rsi <= 30:

            rsi_status = "OVERSOLD"

        elif rsi > 50:

            rsi_status = "POSITIVE_MOMENTUM"

        elif rsi < 50:

            rsi_status = "NEGATIVE_MOMENTUM"

        else:

            rsi_status = "NEUTRAL"

        if histogram is None:

            macd_status = "UNAVAILABLE"

        elif histogram > 0:

            macd_status = "BULLISH"

        elif histogram < 0:

            macd_status = "BEARISH"

        else:

            macd_status = "NEUTRAL"

        return {
            "rsi_status": rsi_status,
            "macd_status": macd_status,
            "rate_of_change_pct": roc,
        }

    # ======================================
    # CROSSOVER DETECTION
    # ======================================

    def detect_crossovers(self, df):

        current = df.iloc[-1]

        previous = df.iloc[-2]

        def crossover(fast, slow):

            values = [
                current[fast],
                current[slow],
                previous[fast],
                previous[slow],
            ]

            if any(pd.isna(v) for v in values):

                return "UNAVAILABLE"

            if (
                previous[fast] <= previous[slow]
                and current[fast] > current[slow]
            ):

                return "BULLISH_CROSSOVER"

            if (
                previous[fast] >= previous[slow]
                and current[fast] < current[slow]
            ):

                return "BEARISH_CROSSOVER"

            return "NO_CROSSOVER"

        return {
            "macd_crossover": crossover(
                "MACD", "MACD_Signal"
            ),
            "sma_50_200_crossover": crossover(
                "SMA_50", "SMA_200"
            ),
        }

    # ======================================
    # VOLATILITY ANALYSIS
    # ======================================

    def analyse_volatility(self, indicators):

        atr_pct = indicators["ATR_Pct"]

        close = indicators["Close"]

        upper = indicators["BB_Upper"]

        lower = indicators["BB_Lower"]

        if atr_pct is None:

            volatility = "UNAVAILABLE"

        elif atr_pct >= 3:

            volatility = "HIGH"

        elif atr_pct >= 1.5:

            volatility = "MODERATE"

        else:

            volatility = "LOW"

        if upper is None or lower is None:

            band_position = "UNAVAILABLE"

        elif close > upper:

            band_position = "ABOVE_UPPER_BAND"

        elif close < lower:

            band_position = "BELOW_LOWER_BAND"

        else:

            band_position = "WITHIN_BANDS"

        return {
            "volatility_regime": volatility,
            "bollinger_position": band_position,
            "atr_pct": atr_pct,
            "bollinger_width_pct":
                indicators["BB_Width_Pct"],
        }

    # ======================================
    # VOLUME ANALYSIS
    # ======================================

    def analyse_volume(self, indicators):

        relative = indicators["Relative_Volume"]

        if relative is None:

            status = "UNAVAILABLE"

        elif relative >= 1.5:

            status = "ABOVE_NORMAL"

        elif relative < 0.5:

            status = "BELOW_NORMAL"

        else:

            status = "NORMAL"

        return {
            "relative_volume": relative,
            "volume_status": status,
        }

    # ======================================
    # SUPPORT AND RESISTANCE
    # ======================================

    def analyse_price_levels(self, indicators):

        close = indicators["Close"]

        support = indicators["Support_20"]

        resistance = indicators["Resistance_20"]

        if support is None or resistance is None:

            status = "UNAVAILABLE"

        elif close > resistance:

            status = "ABOVE_RECENT_RESISTANCE"

        elif close < support:

            status = "BELOW_RECENT_SUPPORT"

        else:

            status = "WITHIN_RECENT_RANGE"

        return {
            "support": support,
            "resistance": resistance,
            "price_level_status": status,
        }

    # ======================================
    # TECHNICAL SIGNAL GENERATION
    # ======================================

    def generate_signal(self, indicators):

        close = indicators["Close"]

        def compare(value, reference):

            if value is None or reference is None:

                return None

            if value > reference:
                return 1

            if value < reference:
                return -1

            return 0

        votes = {
            "short_term_trend": compare(
                close, indicators["SMA_20"]
            ),
            "medium_term_trend": compare(
                close, indicators["SMA_50"]
            ),
            "long_term_trend": compare(
                close, indicators["SMA_200"]
            ),
            "rsi_momentum": compare(
                indicators["RSI_14"], 50
            ),
            "macd_momentum": compare(
                indicators["MACD_Histogram"], 0
            ),
            "rate_of_change": compare(
                indicators["ROC_10"], 0
            ),
        }

        available = [
            value
            for value in votes.values()
            if value is not None
        ]

        bullish = sum(
            value == 1 for value in available
        )

        bearish = sum(
            value == -1 for value in available
        )

        neutral = sum(
            value == 0 for value in available
        )

        score = (
            sum(available) / len(available) * 100
            if available else None
        )

        coverage = (
            len(available) / len(votes) * 100
        )

        if coverage < 75:

            signal = "INSUFFICIENT_DATA"

        elif score >= 50:

            signal = "BULLISH"

        elif score <= -50:

            signal = "BEARISH"

        else:

            signal = "NEUTRAL"

        return {
            "signal": signal,
            "technical_score":
                self.safe_number(score, 2),
            "coverage_pct": round(coverage, 2),
            "bullish_votes": bullish,
            "bearish_votes": bearish,
            "neutral_votes": neutral,
            "indicator_votes": votes,
            "method": "Rule-based technical scoring",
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

        records = data.get(
            "historical_data", []
        )

        df = self.prepare_data(records)

        df = self.calculate_indicators(df)

        indicators = self.extract_latest_indicators(
            df
        )

        trend = self.analyse_trend(indicators)

        momentum = self.analyse_momentum(
            indicators
        )

        volatility = self.analyse_volatility(
            indicators
        )

        volume = self.analyse_volume(indicators)

        levels = self.analyse_price_levels(
            indicators
        )

        signal = self.generate_signal(indicators)

        warnings = list(
            data.get("warnings", [])
        )

        warnings.extend([
            "Technical signals are research "
            "heuristics, not trading instructions.",

            "Indicators use unadjusted OHLC prices; "
            "corporate actions may distort results.",

            "Technical indicators may produce "
            "false or delayed signals.",

            "The latest daily bar may be incomplete.",

            "Technical score is not a calibrated "
            "probability of future returns.",
        ])

        if indicators["SMA_200"] is None:

            warnings.append(
                "Insufficient history for SMA 200."
            )

        if data.get("summary", {}).get(
            "potentially_stale"
        ):

            warnings.append(
                "Technical analysis uses "
                "potentially stale market data."
            )

        if momentum["rsi_status"] in {
            "OVERBOUGHT",
            "OVERSOLD",
        }:

            warnings.append(
                "Extreme RSI does not guarantee "
                "a price reversal."
            )

        return {
            "ticker": state.ticker,

            "data_source": data.get(
                "actual_source"
            ),

            "analysis_date": (
                df["Date"]
                .iloc[-1]
                .strftime("%Y-%m-%d")
            ),

            "historical_records": int(len(df)),

            "indicators": indicators,

            "trend_analysis": trend,

            "momentum_analysis": momentum,

            "volatility_analysis": volatility,

            "volume_analysis": volume,

            "price_levels": levels,

            "crossovers":
                self.detect_crossovers(df),

            "technical_signal": signal,

            "warnings": warnings,

            "live_trading_approved": False,
        }


# ==========================================
# MANUAL DEMONSTRATION
# ==========================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | %(message)s"
        ),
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
        query=f"Technical analysis of {args.ticker}",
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

    result = TechnicalAgent().run(state)

    if result.status.value != "success":

        print(result.error)

        raise SystemExit(1)

    print(json.dumps(
        result.data,
        indent=4,
        allow_nan=False,
    ))

    print(
        "\nPHASE E4 COMPLETED SUCCESSFULLY"
    )
