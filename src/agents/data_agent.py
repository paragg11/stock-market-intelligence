
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from .base_agent import BaseAgent
from .agent_state import AgentState


logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed"


# ==========================================
# DATA AGENT
# ==========================================

class DataAgent(BaseAgent):

    SUPPORTED_TICKERS = {

        "RELIANCE.NS",
        "TCS.NS",
        "INFY.NS",
        "HDFCBANK.NS",
        "ICICIBANK.NS",
    }

    REQUIRED_COLUMNS = [

        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    VALID_PERIODS = {

        "1mo": 31,
        "3mo": 93,
        "6mo": 186,
        "1y": 366,
        "2y": 731,
        "5y": 1827,
    }

    def __init__(self, data_dir=None):

        super().__init__(

            name="data_agent",

            description=(
                "Collects and validates historical "
                "NSE stock market data."
            ),
        )

        self.data_dir = (

            Path(data_dir)

            if data_dir is not None

            else DATA_DIR
        )

    # ======================================
    # VALIDATE REQUEST
    # ======================================

    def validate_request(self, ticker, period, source):

        if ticker not in self.SUPPORTED_TICKERS:

            raise ValueError(
                f"Unsupported ticker: {ticker}"
            )

        if period not in self.VALID_PERIODS:

            raise ValueError(
                f"Unsupported period: {period}"
            )

        if source not in {"auto", "online", "local"}:

            raise ValueError(
                f"Unsupported source: {source}"
            )

    # ======================================
    # DOWNLOAD ONLINE DATA
    # ======================================

    def download_data(self, ticker, period):

        logger.info(
            "Downloading historical data: %s",
            ticker,
        )

        df = yf.download(

            ticker,

            period=period,

            interval="1d",

            auto_adjust=False,

            progress=False,

            threads=False,

            timeout=20,
        )

        if df.empty:

            raise ValueError(
                f"No online data returned for {ticker}"
            )

        if isinstance(df.columns, pd.MultiIndex):

            df.columns = df.columns.get_level_values(0)

        return df.reset_index()

    # ======================================
    # LOAD LOCAL DATA
    # ======================================

    def load_local_data(self, ticker):

        path = self.data_dir / f"{ticker}_clean.csv"

        if not path.exists():

            raise FileNotFoundError(
                f"Local dataset not found: {path}"
            )

        logger.info(
            "Loading local dataset: %s",
            path,
        )

        df = pd.read_csv(path)

        if df.empty:

            raise ValueError(
                "Local dataset is empty."
            )

        return df

    # ======================================
    # CLEAN AND VALIDATE DATA
    # ======================================

    def clean_data(self, df):

        df = df.copy()

        if "Date" not in df.columns:

            raise ValueError(
                "Date column is missing."
            )

        missing_columns = (

            set(self.REQUIRED_COLUMNS)

            - set(df.columns)
        )

        if missing_columns:

            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        original_rows = len(df)

        df["Date"] = pd.to_datetime(

            df["Date"],

            errors="coerce",

            utc=True,
        ).dt.tz_convert(None).dt.normalize()

        numeric_columns = self.REQUIRED_COLUMNS.copy()

        if "Adj Close" in df.columns:

            numeric_columns.append("Adj Close")

        for column in numeric_columns:

            df[column] = pd.to_numeric(

                df[column],

                errors="coerce",
            )

        df = df.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        df = df.dropna(

            subset=["Date"] + self.REQUIRED_COLUMNS
        )

        df = df.sort_values("Date")

        df = df.drop_duplicates(

            subset=["Date"],

            keep="last",
        )

        valid_prices = (

            (df["Open"] > 0)

            & (df["High"] > 0)

            & (df["Low"] > 0)

            & (df["Close"] > 0)

            & (df["Volume"] >= 0)

            & (df["High"] >= df["Low"])

            & (df["High"] >= df["Open"])

            & (df["High"] >= df["Close"])

            & (df["Low"] <= df["Open"])

            & (df["Low"] <= df["Close"])
        )

        df = df.loc[valid_prices].copy()

        df = df.reset_index(drop=True)

        if df.empty:

            raise ValueError(
                "No valid market data remains."
            )

        quality = {

            "original_rows": int(original_rows),

            "valid_rows": int(len(df)),

            "removed_rows": int(
                original_rows - len(df)
            ),

            "quality_score_pct": round(

                len(df) / original_rows * 100,

                2,
            ),
        }

        return df, quality

    # ======================================
    # FILTER REQUESTED PERIOD
    # ======================================

    def filter_period(self, df, period):

        today = (

            pd.Timestamp.now(tz="Asia/Kolkata")

            .tz_localize(None)

            .normalize()
        )

        cutoff = today - pd.Timedelta(

            days=self.VALID_PERIODS[period]
        )

        filtered = df.loc[

            (df["Date"] >= cutoff)

            & (df["Date"] <= today)

        ].copy()

        if len(filtered) < 2:

            raise ValueError(
                "Insufficient data in requested period."
            )

        return filtered.reset_index(drop=True)

    # ======================================
    # SELECT RETURN PRICE SERIES
    # ======================================

    def get_return_prices(self, df):

        if "Adj Close" in df.columns:

            adjusted = df["Adj Close"]

            if (

                adjusted.notna().all()

                and (adjusted > 0).all()
            ):

                return adjusted, "Adj Close"

        return df["Close"], "Close"

    # ======================================
    # CALCULATE MARKET SUMMARY
    # ======================================

    def calculate_summary(self, df):

        prices, price_basis = self.get_return_prices(df)

        returns = prices.pct_change().dropna()

        latest_close = float(
            df["Close"].iloc[-1]
        )

        first_price = float(
            prices.iloc[0]
        )

        last_price = float(
            prices.iloc[-1]
        )

        total_return = (

            last_price / first_price - 1

        ) * 100

        daily_return = float(
            returns.iloc[-1] * 100
        )

        volatility = (

            float(returns.std() * np.sqrt(252) * 100)

            if len(returns) >= 2

            else None
        )

        today = (

            pd.Timestamp.now(tz="Asia/Kolkata")

            .tz_localize(None)

            .normalize()
        )

        last_date = df["Date"].iloc[-1]

        data_age_days = int(
            (today - last_date).days
        )

        return {

            "latest_close": round(latest_close, 2),

            "period_return_pct": round(
                total_return, 4
            ),

            "latest_daily_return_pct": round(
                daily_return, 4
            ),

            "annualized_volatility_pct": (

                round(volatility, 4)

                if volatility is not None

                else None
            ),

            "period_high": round(
                float(df["High"].max()), 2
            ),

            "period_low": round(
                float(df["Low"].min()), 2
            ),

            "average_volume": round(
                float(df["Volume"].mean()), 2
            ),

            "latest_volume": int(
                df["Volume"].iloc[-1]
            ),

            "start_date": (
                df["Date"].iloc[0].strftime("%Y-%m-%d")
            ),

            "end_date": (
                last_date.strftime("%Y-%m-%d")
            ),

            "trading_records": int(len(df)),

            "return_price_basis": price_basis,

            "data_age_days": data_age_days,

            "potentially_stale": data_age_days > 7,

            "latest_bar_finality": "unverified",
        }

    # ======================================
    # SERIALIZE HISTORICAL RECORDS
    # ======================================

    def serialize_records(self, df):

        columns = [

            "Date",

            *self.REQUIRED_COLUMNS,
        ]

        if "Adj Close" in df.columns:

            columns.append("Adj Close")

        records = df[columns].copy()

        records["Date"] = (

            records["Date"].dt.strftime("%Y-%m-%d")
        )

        import json

        return json.loads(

            records.to_json(

                orient="records",

                double_precision=10,
            )
        )

    # ======================================
    # LOAD AND VALIDATE A SOURCE
    # ======================================

    def prepare_data(self, ticker, period, source):

        if source == "online":

            raw = self.download_data(ticker, period)

        else:

            raw = self.load_local_data(ticker)

        cleaned, quality = self.clean_data(raw)

        filtered = self.filter_period(

            cleaned,

            period,
        )

        return filtered, quality

    # ======================================
    # MAIN AGENT EXECUTION
    # ======================================

    def execute(self, state: AgentState):

        ticker = state.ticker

        period = state.get_context(

            "period",

            "1y",
        )

        requested_source = state.get_context(

            "data_source",

            "auto",
        )

        self.validate_request(

            ticker,

            period,

            requested_source,
        )

        warnings = []

        if requested_source == "auto":

            try:

                df, quality = self.prepare_data(

                    ticker,

                    period,

                    "online",
                )

                actual_source = "online"

            except Exception as exc:

                logger.warning(

                    "Online source failed: %s",

                    exc,
                )

                warnings.append(

                    "Online data unavailable or invalid. "
                    "Local fallback attempted."
                )

                df, quality = self.prepare_data(

                    ticker,

                    period,

                    "local",
                )

                actual_source = "local"

        else:

            df, quality = self.prepare_data(

                ticker,

                period,

                requested_source,
            )

            actual_source = requested_source

        summary = self.calculate_summary(df)

        if summary["potentially_stale"]:

            warnings.append(

                "Historical data may be outdated."
            )

        if summary["return_price_basis"] == "Close":

            warnings.append(

                "Unadjusted prices used for returns. "
                "Corporate actions may affect results."
            )

        warnings.append(

            "Latest daily bar may be incomplete "
            "during market hours."
        )

        result = {

            "ticker": ticker,

            "requested_period": period,

            "requested_source": requested_source,

            "actual_source": actual_source,

            "source_provider": (

                "Yahoo Finance"

                if actual_source == "online"

                else "Local processed CSV"
            ),

            "summary": summary,

            "data_quality": quality,

            "historical_data": self.serialize_records(df),

            "warnings": warnings,
        }

        logger.info(

            "Data Agent collected %s records for %s",

            len(df),

            ticker,
        )

        return result


# ==========================================
# MANUAL DEMONSTRATION
# ==========================================

if __name__ == "__main__":

    import argparse
    import json

    logging.basicConfig(

        level=logging.INFO,

        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--ticker",

        default="RELIANCE.NS",
    )

    parser.add_argument(

        "--period",

        default="1y",
    )

    parser.add_argument(

        "--source",

        choices=["auto", "online", "local"],

        default="auto",
    )

    args = parser.parse_args()

    state = AgentState(

        query=f"Collect market data for {args.ticker}",

        ticker=args.ticker,
    )

    state.update_context("period", args.period)

    state.update_context("data_source", args.source)

    agent = DataAgent()

    result = agent.run(state)

    if result.status.value != "success":

        print(result.error)

        raise SystemExit(1)

    output = {

        key: value

        for key, value in result.data.items()

        if key != "historical_data"
    }

    print(json.dumps(output, indent=4))

    print("\nPHASE E2 COMPLETED SUCCESSFULLY")
