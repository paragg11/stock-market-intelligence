
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "data/reports/backtesting"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ==========================================
# LOAD REPORTS
# ==========================================

def load_json(filename):

    path = REPORT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Required report missing: {path}"
        )

    with open(path, encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            f"Invalid report: {filename}"
        )

    return data


def load_reports():

    reports = {

        "portfolio": load_json(
            "portfolio_summary.json"
        ),

        "risk": load_json(
            "risk_metrics_summary.json"
        ),

        "transaction_costs": load_json(
            "cost_adjusted_summary.json"
        ),

        "benchmark": load_json(
            "benchmark_summary.json"
        ),
    }

    comparison = pd.read_csv(
        REPORT_DIR / "benchmark_comparison.csv"
    )

    required = {
        "Strategy",
        "initial_capital",
        "final_equity",
        "total_return_pct",
    }

    missing = required - set(comparison.columns)

    if missing:
        raise ValueError(
            f"Missing benchmark columns: {missing}"
        )

    if comparison["Strategy"].duplicated().any():
        raise ValueError(
            "Duplicate benchmark strategies."
        )

    expected = {
        "ML Strategy",
        "NIFTY 50",
        "Buy and Hold",
    }

    if set(comparison["Strategy"]) != expected:
        raise ValueError(
            "Unexpected benchmark strategies."
        )

    logger.info("All required reports loaded.")

    return reports, comparison


# ==========================================
# SAFE NUMERIC CONVERSION
# ==========================================

def safe_number(value):

    try:

        value = float(value)

        return value if math.isfinite(value) else None

    except (TypeError, ValueError):

        return None


def format_number(value, suffix=""):

    value = safe_number(value)

    if value is None:
        return "N/A"

    return f"{value:,.2f}{suffix}"


# ==========================================
# VALIDATE REPORT CONSISTENCY
# ==========================================

def validate_reports(reports, comparison):

    risk = reports["risk"]

    portfolio = reports["portfolio"]

    strategy = comparison.loc[
        comparison["Strategy"] == "ML Strategy"
    ].iloc[0]

    initial = safe_number(
        risk.get("initial_capital")
    )

    final = safe_number(
        risk.get("final_equity")
    )

    total_return = safe_number(
        risk.get("total_return_pct")
    )

    if initial is None or initial <= 0:
        raise ValueError("Invalid initial capital.")

    if final is None or final <= 0:
        raise ValueError("Invalid final equity.")

    expected_return = (
        final / initial - 1
    ) * 100

    if total_return is None or not math.isclose(
        expected_return,
        total_return,
        abs_tol=0.01,
    ):
        raise ValueError(
            "Risk report return mismatch."
        )

    checks = [
        (
            initial,
            portfolio.get("initial_capital"),
            "Portfolio initial capital",
        ),
        (
            initial,
            strategy["initial_capital"],
            "Benchmark initial capital",
        ),
        (
            final,
            strategy["final_equity"],
            "Benchmark final equity",
        ),
        (
            total_return,
            strategy["total_return_pct"],
            "Benchmark strategy return",
        ),
    ]

    for expected, actual, label in checks:

        actual = safe_number(actual)

        if actual is None or not math.isclose(
            expected,
            actual,
            abs_tol=0.01,
        ):
            raise ValueError(
                f"Inconsistent report: {label}"
            )

    logger.info("Report consistency checks passed.")


# ==========================================
# STRATEGY ASSESSMENT
# ==========================================

def assess_strategy(risk, benchmark):

    total_return = safe_number(
        risk.get("total_return_pct")
    )

    sharpe = safe_number(
        risk.get("sharpe_ratio")
    )

    drawdown = safe_number(
        risk.get("maximum_drawdown_pct")
    )

    profit_factor = safe_number(
        risk.get("profit_factor")
    )

    excess_return = safe_number(
        benchmark.get(
            "strategy_vs_nifty", {}
        ).get(
            "total_excess_return_pct_points"
        )
    )

    buy_hold_excess = safe_number(
        benchmark.get(
            "strategy_vs_buy_and_hold", {}
        ).get(
            "total_excess_return_pct_points"
        )
    )

    rules = {

        "positive_return": (
            None if total_return is None
            else total_return > 0
        ),

        "sharpe_at_least_one": (
            None if sharpe is None
            else sharpe >= 1
        ),

        "drawdown_at_most_20_pct": (
            None if drawdown is None
            else 0 <= drawdown <= 20
        ),

        "profit_factor_above_one": (
            None if profit_factor is None
            else profit_factor > 1
        ),

        "outperformed_nifty": (
            None if excess_return is None
            else excess_return > 0
        ),

        "outperformed_buy_and_hold": (
            None if buy_hold_excess is None
            else buy_hold_excess > 0
        ),
    }

    passed = sum(
        value is True
        for value in rules.values()
    )

    failed = sum(
        value is False
        for value in rules.values()
    )

    unavailable = sum(
        value is None
        for value in rules.values()
    )

    if unavailable:
        assessment = "INSUFFICIENT_METRICS"

    elif passed == len(rules):
        assessment = "PROMISING_HISTORICAL_RESULTS"

    elif passed >= 3:
        assessment = "MIXED_HISTORICAL_RESULTS"

    else:
        assessment = "WEAK_HISTORICAL_RESULTS"

    return {

        "assessment": assessment,

        "rules": rules,

        "passed_checks": passed,

        "failed_checks": failed,

        "unavailable_checks": unavailable,

        "total_checks": len(rules),

        "score_pct": (
            passed / len(rules) * 100
        ),

        "live_trading_approved": False,

        "method": "Heuristic research assessment",
    }


# ==========================================
# BUILD CONSOLIDATED REPORT
# ==========================================

def build_report(reports, comparison):

    validate_reports(reports, comparison)

    risk = reports["risk"]

    benchmark = reports["benchmark"]

    performance_keys = [

        "initial_capital",
        "final_equity",
        "net_profit_loss",
        "total_return_pct",
        "cagr_pct",
        "total_trades",
        "winning_trades",
        "losing_trades",
        "win_rate_pct",
        "profit_factor",
        "average_trade_pnl",
    ]

    risk_keys = [

        "sharpe_ratio",
        "sortino_ratio",
        "calmar_ratio",
        "maximum_drawdown_pct",
        "annualized_volatility_pct",
        "var_95_daily_loss_pct",
        "cvar_95_daily_loss_pct",
    ]

    comparison_records = json.loads(
        comparison.to_json(orient="records")
    )

    report = {

        "project": "Stock Market Intelligence",

        "report_version": "1.0",

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "backtest_period": {

            "start_date": benchmark.get(
                "start_date"
            ),

            "end_date": benchmark.get(
                "end_date"
            ),

            "trading_sessions": benchmark.get(
                "trading_sessions"
            ),
        },

        "stocks": benchmark.get("stocks", []),

        "performance": {

            key: risk.get(key)
            for key in performance_keys
        },

        "risk_metrics": {

            key: risk.get(key)
            for key in risk_keys
        },

        "transaction_costs": reports[
            "transaction_costs"
        ],

        "benchmark_comparison": comparison_records,

        "relative_performance": {

            "vs_nifty": benchmark.get(
                "strategy_vs_nifty", {}
            ),

            "vs_buy_and_hold": benchmark.get(
                "strategy_vs_buy_and_hold", {}
            ),
        },

        "strategy_assessment": assess_strategy(
            risk, benchmark
        ),

        "limitations": [

            "Historical performance does not "
            "guarantee future results.",

            "Previously evaluated test data "
            "is not an untouched holdout.",

            "Transaction cost assumptions "
            "require independent verification.",

            "Passive benchmarks exclude "
            "transaction costs.",

            "NIFTY price index and adjusted "
            "stock prices differ in dividend treatment.",

            "Isolated missing benchmark prices "
            "may have been forward-filled.",

            "Assessment thresholds are "
            "research heuristics.",

            "Independent forward testing "
            "is required before live trading.",
        ],
    }

    return report


# ==========================================
# GENERATE HTML REPORT
# ==========================================

def generate_html(report, comparison):

    from html import escape

    performance = report["performance"]

    risk = report["risk_metrics"]

    assessment = report["strategy_assessment"]

    def metric_table(metrics):

        rows = []

        for key, value in metrics.items():

            label = key.replace(
                "_", " "
            ).title()

            suffix = "%" if key.endswith(
                "_pct"
            ) else ""

            rows.append(
                "<tr>"
                f"<td>{escape(label)}</td>"
                f"<td>{format_number(value, suffix)}</td>"
                "</tr>"
            )

        return (
            "<table>"
            + "".join(rows)
            + "</table>"
        )

    charts = [

        ("benchmark_equity_curve.png",
         "Benchmark Equity Curve"),

        ("benchmark_returns.png",
         "Cumulative Returns"),

        ("portfolio_drawdown.png",
         "Portfolio Drawdown"),

        ("rolling_volatility.png",
         "Rolling Volatility"),

        ("rolling_sharpe_ratio.png",
         "Rolling Sharpe Ratio"),

        ("daily_return_distribution.png",
         "Daily Return Distribution"),
    ]

    chart_html = ""

    for filename, title in charts:

        if (REPORT_DIR / filename).exists():

            chart_html += (
                "<section>"
                f"<h3>{escape(title)}</h3>"
                f'<img src="{filename}" '
                f'alt="{escape(title)}">'
                "</section>"
            )

    rule_html = ""

    for rule, result in assessment["rules"].items():

        status = (
            "PASS" if result is True
            else "FAIL" if result is False
            else "UNAVAILABLE"
        )

        label = rule.replace("_", " ").title()

        rule_html += (
            "<tr>"
            f"<td>{escape(label)}</td>"
            f"<td>{status}</td>"
            "</tr>"
        )

    limitations = "".join(

        f"<li>{escape(item)}</li>"

        for item in report["limitations"]
    )

    benchmark_table = comparison.to_html(
        index=False,
        float_format=lambda x: f"{x:,.2f}",
        escape=True,
    )

    period = report["backtest_period"]

    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport"
      content="width=device-width, initial-scale=1">

<title>Stock Market Intelligence Report</title>

<style>

body {{
    font-family: Arial, sans-serif;
    background: #f1f5f9;
    color: #172033;
    margin: 0;
    padding: 25px;
}}

.container {{
    max-width: 1200px;
    margin: auto;
}}

header {{
    background: #10243b;
    color: white;
    padding: 30px;
    border-radius: 12px;
}}

section {{
    background: white;
    padding: 24px;
    margin-top: 20px;
    border-radius: 10px;
    overflow-x: auto;
}}

h2 {{
    color: #10243b;
}}

table {{
    width: 100%;
    border-collapse: collapse;
}}

td, th {{
    padding: 12px;
    border-bottom: 1px solid #e2e8f0;
    text-align: left;
}}

th {{
    background: #e2e8f0;
}}

img {{
    width: 100%;
    height: auto;
}}

.kpis {{
    display: grid;
    grid-template-columns:
        repeat(auto-fit, minmax(180px, 1fr));
    gap: 15px;
    margin-top: 20px;
}}

.kpi {{
    background: white;
    padding: 20px;
    border-radius: 10px;
}}

.kpi strong {{
    display: block;
    font-size: 26px;
    margin-top: 10px;
}}

.warning {{
    border-left: 4px solid #d97706;
}}

footer {{
    text-align: center;
    padding: 25px;
    color: #64748b;
}}

</style>
</head>

<body>
<div class="container">

<header>

<h1>Stock Market Intelligence</h1>

<p>Automated Financial Backtesting Report</p>

<p>
{escape(str(period["start_date"]))}
to
{escape(str(period["end_date"]))}
</p>

<p>IIQF Capstone Project</p>

</header>

<div class="kpis">

<div class="kpi">
Total Return
<strong>
{format_number(performance.get("total_return_pct"), "%")}
</strong>
</div>

<div class="kpi">
Sharpe Ratio
<strong>
{format_number(risk.get("sharpe_ratio"))}
</strong>
</div>

<div class="kpi">
Maximum Drawdown
<strong>
{format_number(risk.get("maximum_drawdown_pct"), "%")}
</strong>
</div>

<div class="kpi">
Win Rate
<strong>
{format_number(performance.get("win_rate_pct"), "%")}
</strong>
</div>

</div>

<section>
<h2>Portfolio Performance</h2>
{metric_table(performance)}
</section>

<section>
<h2>Financial Risk Metrics</h2>
{metric_table(risk)}
</section>

<section>
<h2>Benchmark Comparison</h2>
{benchmark_table}
</section>

<section>
<h2>Relative Performance vs NIFTY 50</h2>
{metric_table(report["relative_performance"]["vs_nifty"])}
</section>

<section>
<h2>Relative Performance vs Buy and Hold</h2>
{metric_table(report["relative_performance"]["vs_buy_and_hold"])}
</section>

<section>
<h2>Strategy Assessment</h2>

<p>
{escape(assessment["assessment"])}
</p>

<p>
Checks passed:
{assessment["passed_checks"]}
/
{assessment["total_checks"]}
</p>

<table>
{rule_html}
</table>

</section>

{chart_html}

<section class="warning">

<h2>Research Limitations</h2>

<ul>
{limitations}
</ul>

<p>
This report does not approve live trading.
</p>

</section>

<footer>
Stock Market Intelligence |
IIQF Capstone Project
</footer>

</div>
</body>
</html>
"""

    output = REPORT_DIR / "final_backtesting_report.html"

    output.write_text(
        html,
        encoding="utf-8",
    )

    logger.info("HTML report saved: %s", output)


# ==========================================
# SAVE MACHINE-READABLE REPORT
# ==========================================

def save_report(report):

    output = REPORT_DIR / "final_backtesting_report.json"

    with open(
        output,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    summary = {

        **report["performance"],

        **report["risk_metrics"],

        "assessment": report[
            "strategy_assessment"
        ]["assessment"],

        "score_pct": report[
            "strategy_assessment"
        ]["score_pct"],
    }

    pd.DataFrame([summary]).to_csv(

        REPORT_DIR / "final_backtesting_summary.csv",

        index=False,
    )

    logger.info("JSON and CSV reports saved.")


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    logger.info("PHASE D7 STARTED")

    reports, comparison = load_reports()

    report = build_report(
        reports,
        comparison,
    )

    save_report(report)

    generate_html(
        report,
        comparison,
    )

    print("\nFINAL BACKTESTING PERFORMANCE")
    print("=" * 60)

    print(json.dumps(
        report["performance"],
        indent=4,
    ))

    print("\nSTRATEGY ASSESSMENT")

    print(json.dumps(
        report["strategy_assessment"],
        indent=4,
    ))

    logger.info(
        "PHASE D7 COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
