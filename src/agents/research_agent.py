
import argparse
import json
import logging
import math

from datetime import datetime, timezone

import yfinance as yf

from .base_agent import BaseAgent
from .agent_state import AgentState
from .data_agent import DataAgent


logger = logging.getLogger(__name__)


# ==========================================
# FUNDAMENTAL RESEARCH AGENT
# ==========================================

class ResearchAgent(BaseAgent):

    def __init__(self):

        super().__init__(
            name="research_agent",
            description=(
                "Collects company fundamentals, "
                "valuation, growth, profitability "
                "and financial health metrics."
            ),
        )

    # ======================================
    # SAFE NUMERIC CONVERSION
    # ======================================

    @staticmethod
    def safe_number(value):

        if isinstance(value, bool):
            return None

        try:

            number = float(value)

            if not math.isfinite(number):
                return None

            return number

        except (TypeError, ValueError):

            return None

    @classmethod
    def safe_percentage(cls, value):

        number = cls.safe_number(value)

        if number is None:
            return None

        return round(number * 100, 4)

    @staticmethod
    def safe_text(value):

        if not isinstance(value, str):
            return None

        return value.strip() or None

    # ======================================
    # VALIDATE TICKER
    # ======================================

    def validate_ticker(self, ticker):

        if ticker not in DataAgent.SUPPORTED_TICKERS:

            raise ValueError(
                f"Unsupported ticker: {ticker}"
            )

    # ======================================
    # FETCH COMPANY FUNDAMENTALS
    # ======================================

    def fetch_fundamentals(self, ticker):

        logger.info(
            "Fetching fundamentals for %s",
            ticker,
        )

        stock = yf.Ticker(ticker)

        info = stock.get_info()

        if not isinstance(info, dict) or not info:

            raise ValueError(
                f"No fundamental data for {ticker}"
            )

        reported_symbol = info.get("symbol")

        if reported_symbol and (
            str(reported_symbol).upper() != ticker
        ):

            raise ValueError(
                "Returned company symbol mismatch."
            )

        return info

    # ======================================
    # COMPANY PROFILE
    # ======================================

    def extract_company_profile(self, info):

        return {

            "company_name": self.safe_text(
                info.get("longName")
                or info.get("shortName")
            ),

            "sector": self.safe_text(
                info.get("sector")
            ),

            "industry": self.safe_text(
                info.get("industry")
            ),

            "country": self.safe_text(
                info.get("country")
            ),

            "currency": self.safe_text(
                info.get("currency")
            ),

            "financial_currency": self.safe_text(
                info.get("financialCurrency")
            ),

            "website": self.safe_text(
                info.get("website")
            ),

            "employees": self.safe_number(
                info.get("fullTimeEmployees")
            ),

            "business_summary": self.safe_text(
                info.get("longBusinessSummary")
            ),
        }

    # ======================================
    # VALUATION METRICS
    # ======================================

    def extract_valuation(self, info):

        return {

            "market_cap": self.safe_number(
                info.get("marketCap")
            ),

            "enterprise_value": self.safe_number(
                info.get("enterpriseValue")
            ),

            "trailing_pe": self.safe_number(
                info.get("trailingPE")
            ),

            "forward_pe": self.safe_number(
                info.get("forwardPE")
            ),

            "price_to_book": self.safe_number(
                info.get("priceToBook")
            ),

            "price_to_sales": self.safe_number(
                info.get(
                    "priceToSalesTrailing12Months"
                )
            ),

            "enterprise_to_ebitda": self.safe_number(
                info.get("enterpriseToEbitda")
            ),

            "trailing_eps": self.safe_number(
                info.get("trailingEps")
            ),

            "forward_eps": self.safe_number(
                info.get("forwardEps")
            ),
        }

    # ======================================
    # PROFITABILITY METRICS
    # ======================================

    def extract_profitability(self, info):

        return {

            "return_on_equity_pct":
                self.safe_percentage(
                    info.get("returnOnEquity")
                ),

            "return_on_assets_pct":
                self.safe_percentage(
                    info.get("returnOnAssets")
                ),

            "profit_margin_pct":
                self.safe_percentage(
                    info.get("profitMargins")
                ),

            "operating_margin_pct":
                self.safe_percentage(
                    info.get("operatingMargins")
                ),

            "gross_margin_pct":
                self.safe_percentage(
                    info.get("grossMargins")
                ),

            "ebitda_margin_pct":
                self.safe_percentage(
                    info.get("ebitdaMargins")
                ),
        }

    # ======================================
    # GROWTH METRICS
    # ======================================

    def extract_growth(self, info):

        return {

            "revenue_growth_pct":
                self.safe_percentage(
                    info.get("revenueGrowth")
                ),

            "earnings_growth_pct":
                self.safe_percentage(
                    info.get("earningsGrowth")
                ),

            "earnings_quarterly_growth_pct":
                self.safe_percentage(
                    info.get(
                        "earningsQuarterlyGrowth"
                    )
                ),

            "total_revenue": self.safe_number(
                info.get("totalRevenue")
            ),

            "revenue_per_share": self.safe_number(
                info.get("revenuePerShare")
            ),
        }

    # ======================================
    # FINANCIAL HEALTH
    # ======================================

    def extract_financial_health(self, info):

        return {

            "total_cash": self.safe_number(
                info.get("totalCash")
            ),

            "total_debt": self.safe_number(
                info.get("totalDebt")
            ),

            # Yahoo Finance commonly reports
            # debt-to-equity in percentage units.
            # Do not multiply by 100 again.

            "debt_to_equity_provider_pct":
                self.safe_number(
                    info.get("debtToEquity")
                ),

            "current_ratio": self.safe_number(
                info.get("currentRatio")
            ),

            "quick_ratio": self.safe_number(
                info.get("quickRatio")
            ),

            "free_cash_flow": self.safe_number(
                info.get("freeCashflow")
            ),

            "operating_cash_flow": self.safe_number(
                info.get("operatingCashflow")
            ),
        }

    # ======================================
    # MARKET INFORMATION
    # ======================================

    def extract_market_information(self, info):

        return {

            "current_price": self.safe_number(
                info.get("currentPrice")
                or info.get("regularMarketPrice")
            ),

            "fifty_two_week_high":
                self.safe_number(
                    info.get("fiftyTwoWeekHigh")
                ),

            "fifty_two_week_low":
                self.safe_number(
                    info.get("fiftyTwoWeekLow")
                ),

            "beta": self.safe_number(
                info.get("beta")
            ),

            "average_volume": self.safe_number(
                info.get("averageVolume")
            ),
        }

    # ======================================
    # SECTOR CLASSIFICATION
    # ======================================

    @staticmethod
    def is_financial_company(ticker, profile):

        known_banks = {
            "HDFCBANK.NS",
            "ICICIBANK.NS",
        }

        sector = (
            profile.get("sector") or ""
        ).lower()

        industry = (
            profile.get("industry") or ""
        ).lower()

        return (
            ticker in known_banks
            or "financial" in sector
            or "bank" in industry
            or "insurance" in industry
        )

    # ======================================
    # FUNDAMENTAL ASSESSMENT
    # ======================================

    def assess_fundamentals(
        self,
        ticker,
        profile,
        valuation,
        profitability,
        growth,
        health,
    ):

        strengths = []
        concerns = []
        unavailable = []
        not_applicable = []
        observations = []
        checks = {}

        financial_company = (
            self.is_financial_company(
                ticker,
                profile,
            )
        )

        def evaluate(
            name,
            value,
            condition,
            positive_message,
            negative_message,
        ):

            if value is None:

                checks[name] = None
                unavailable.append(name)
                return

            passed = bool(condition(value))

            checks[name] = passed

            if passed:
                strengths.append(positive_message)
            else:
                concerns.append(negative_message)

        # ----------------------------------
        # PROFITABILITY
        # ----------------------------------

        evaluate(
            "positive_eps",
            valuation.get("trailing_eps"),
            lambda x: x > 0,
            "Positive trailing earnings per share.",
            "Non-positive trailing earnings per share.",
        )

        evaluate(
            "positive_roe",
            profitability.get(
                "return_on_equity_pct"
            ),
            lambda x: x > 0,
            "Positive return on equity.",
            "Non-positive return on equity.",
        )

        evaluate(
            "positive_profit_margin",
            profitability.get(
                "profit_margin_pct"
            ),
            lambda x: x > 0,
            "Positive reported profit margin.",
            "Non-positive reported profit margin.",
        )

        # ----------------------------------
        # GROWTH
        # ----------------------------------

        evaluate(
            "positive_revenue_growth",
            growth.get("revenue_growth_pct"),
            lambda x: x > 0,
            "Positive reported revenue growth.",
            "Flat or negative revenue growth.",
        )

        evaluate(
            "positive_earnings_growth",
            growth.get("earnings_growth_pct"),
            lambda x: x > 0,
            "Positive reported earnings growth.",
            "Flat or negative earnings growth.",
        )

        # ----------------------------------
        # NON-FINANCIAL COMPANY CHECKS
        # ----------------------------------

        if not financial_company:

            evaluate(
                "positive_free_cash_flow",
                health.get("free_cash_flow"),
                lambda x: x > 0,
                "Positive reported free cash flow.",
                "Non-positive reported free cash flow.",
            )

            evaluate(
                "current_ratio_at_least_one",
                health.get("current_ratio"),
                lambda x: x >= 1,
                "Current assets cover current liabilities.",
                "Current ratio below one.",
            )

            evaluate(
                "debt_to_equity_at_most_100_pct",
                health.get(
                    "debt_to_equity_provider_pct"
                ),
                lambda x: 0 <= x <= 100,
                "Debt-to-equity within screening range.",
                "Debt-to-equity outside screening range.",
            )

        else:

            not_applicable.extend([
                "positive_free_cash_flow",
                "current_ratio_at_least_one",
                "debt_to_equity_at_most_100_pct",
            ])

            observations.append(
                "Banking and financial companies "
                "require sector-specific capital "
                "adequacy, asset quality and "
                "liquidity analysis."
            )

        # ----------------------------------
        # VALUATION OBSERVATIONS
        # ----------------------------------

        pe = valuation.get("trailing_pe")

        if pe is None:

            observations.append(
                "Trailing P/E is unavailable."
            )

        elif pe <= 0:

            observations.append(
                "Non-positive P/E is not suitable "
                "for conventional valuation comparison."
            )

        else:

            observations.append(
                f"Trailing P/E is {pe:.2f}. "
                "Compare with sector peers and "
                "historical valuation ranges."
            )

        # ----------------------------------
        # ASSESSMENT SUMMARY
        # ----------------------------------

        passed = sum(
            value is True
            for value in checks.values()
        )

        failed = sum(
            value is False
            for value in checks.values()
        )

        available = passed + failed

        coverage = (
            available / len(checks) * 100
            if checks else 0
        )

        score = (
            passed / available * 100
            if available else None
        )

        if coverage < 75:

            assessment = "INSUFFICIENT_DATA"

        elif score >= 75:

            assessment = "MOST_SCREENING_CHECKS_PASSED"

        elif score >= 50:

            assessment = "MIXED_FUNDAMENTALS"

        else:

            assessment = "MULTIPLE_FUNDAMENTAL_CONCERNS"

        return {

            "assessment": assessment,

            "financial_company": financial_company,

            "screening_score_pct": (
                round(score, 2)
                if score is not None else None
            ),

            "data_coverage_pct": round(
                coverage, 2
            ),

            "passed_checks": passed,

            "failed_checks": failed,

            "unavailable_checks": unavailable,

            "not_applicable_checks": not_applicable,

            "checks": checks,

            "strengths": strengths,

            "concerns": concerns,

            "observations": observations,

            "method": (
                "Rule-based fundamental screening"
            ),

            "investment_recommendation": None,
        }

    # ======================================
    # MAIN AGENT EXECUTION
    # ======================================

    def execute(self, state: AgentState):

        ticker = state.ticker

        self.validate_ticker(ticker)

        info = self.fetch_fundamentals(ticker)

        profile = self.extract_company_profile(info)

        valuation = self.extract_valuation(info)

        profitability = self.extract_profitability(
            info
        )

        growth = self.extract_growth(info)

        health = self.extract_financial_health(info)

        market = self.extract_market_information(
            info
        )

        assessment = self.assess_fundamentals(
            ticker,
            profile,
            valuation,
            profitability,
            growth,
            health,
        )

        data_agent = state.get_agent_data(
            "data_agent"
        )

        market_context = data_agent.get(
            "summary", {}
        )

        warnings = [

            "Fundamental information is a current "
            "provider snapshot, not point-in-time "
            "historical financial data.",

            "Provider metrics may be delayed, "
            "incomplete or revised.",

            "Screening thresholds are research "
            "heuristics, not investment ratings.",

            "Valuation requires sector and "
            "historical comparisons.",

            "Reported figures should be verified "
            "against company financial statements.",
        ]

        if not market_context:

            warnings.append(
                "Data Agent market context unavailable."
            )

        if assessment["financial_company"]:

            warnings.append(
                "Bank-specific metrics such as "
                "GNPA, NNPA, NIM and capital "
                "adequacy are not included."
            )

        result = {

            "ticker": ticker,

            "source": "Yahoo Finance",

            "retrieved_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "company_profile": profile,

            "valuation": valuation,

            "profitability": profitability,

            "growth": growth,

            "financial_health": health,

            "market_information": market,

            "market_context": market_context,

            "fundamental_assessment": assessment,

            "warnings": warnings,

            "point_in_time_safe": False,

            "live_trading_approved": False,
        }

        logger.info(
            "Research completed for %s",
            ticker,
        )

        return result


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

    args = parser.parse_args()

    state = AgentState(
        query=f"Research {args.ticker}",
        ticker=args.ticker,
    )

    agent = ResearchAgent()

    result = agent.run(state)

    if result.status.value != "success":

        print(result.error)

        raise SystemExit(1)

    print(
        json.dumps(
            result.data,
            indent=4,
            allow_nan=False,
        )
    )

    print(
        "\nPHASE E3 COMPLETED SUCCESSFULLY"
    )
