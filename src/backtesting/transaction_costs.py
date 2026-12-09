
import math
from dataclasses import dataclass, asdict


# ==========================================
# TRANSACTION COST CONFIGURATION
# ==========================================

@dataclass(frozen=True)
class CostConfig:

    brokerage_per_order: float = 0.0

    stt_buy_rate: float = 0.001
    stt_sell_rate: float = 0.001

    exchange_rate: float = 0.0000297
    sebi_rate: float = 0.000001

    gst_rate: float = 0.18
    stamp_duty_rate: float = 0.00015

    dp_charge: float = 15.34

    slippage_rate: float = 0.0005

    def __post_init__(self):

        for name, value in asdict(self).items():

            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    f"Invalid cost parameter: {name}"
                )

        if self.slippage_rate >= 1:
            raise ValueError("Invalid slippage rate.")


DEFAULT_COST_CONFIG = CostConfig()


# ==========================================
# APPLY EXECUTION SLIPPAGE
# ==========================================

def apply_slippage(
    price,
    side,
    config=DEFAULT_COST_CONFIG,
):

    if not math.isfinite(price) or price <= 0:
        raise ValueError("Invalid execution price.")

    side = side.upper()

    if side == "BUY":

        return price * (
            1 + config.slippage_rate
        )

    if side == "SELL":

        return price * (
            1 - config.slippage_rate
        )

    raise ValueError("Invalid order side.")


# ==========================================
# CALCULATE ORDER CHARGES
# ==========================================

def calculate_charges(
    price,
    quantity,
    side,
    config=DEFAULT_COST_CONFIG,
):

    if not math.isfinite(price) or price <= 0:
        raise ValueError("Invalid price.")

    if quantity < 0 or int(quantity) != quantity:
        raise ValueError("Invalid quantity.")

    side = side.upper()

    if side not in {"BUY", "SELL"}:
        raise ValueError("Invalid order side.")

    turnover = price * quantity

    brokerage = (
        config.brokerage_per_order
        if quantity > 0 else 0.0
    )

    stt_rate = (
        config.stt_buy_rate
        if side == "BUY"
        else config.stt_sell_rate
    )

    stt = turnover * stt_rate

    exchange = (
        turnover * config.exchange_rate
    )

    sebi = turnover * config.sebi_rate

    gst = (
        brokerage + exchange + sebi
    ) * config.gst_rate

    stamp_duty = (
        turnover * config.stamp_duty_rate
        if side == "BUY" else 0.0
    )

    dp = (
        config.dp_charge
        if side == "SELL" and quantity > 0
        else 0.0
    )

    charges = {

        "brokerage": brokerage,

        "stt": stt,

        "exchange": exchange,

        "sebi": sebi,

        "gst": gst,

        "stamp_duty": stamp_duty,

        "dp_charges": dp,
    }

    charges["total"] = sum(charges.values())

    return charges


# ==========================================
# COST-ADJUSTED POSITION SIZING
# ==========================================

def calculate_affordable_quantity(
    capital,
    reference_price,
    config=DEFAULT_COST_CONFIG,
):

    if not math.isfinite(capital) or capital < 0:
        raise ValueError("Invalid capital.")

    buy_price = apply_slippage(
        reference_price,
        "BUY",
        config,
    )

    low = 0
    high = int(capital // buy_price)

    while low < high:

        quantity = (low + high + 1) // 2

        charges = calculate_charges(
            buy_price,
            quantity,
            "BUY",
            config,
        )

        required_capital = (
            buy_price * quantity
            + charges["total"]
        )

        if required_capital <= capital:
            low = quantity
        else:
            high = quantity - 1

    return low


# ==========================================
# CALCULATE COMPLETE TRADE COSTS
# ==========================================

def calculate_trade_costs(
    entry_price,
    exit_price,
    quantity,
    config=DEFAULT_COST_CONFIG,
):

    if quantity <= 0:
        raise ValueError(
            "Trade quantity must be positive."
        )

    executed_buy = apply_slippage(
        entry_price,
        "BUY",
        config,
    )

    executed_sell = apply_slippage(
        exit_price,
        "SELL",
        config,
    )

    buy_charges = calculate_charges(
        executed_buy,
        quantity,
        "BUY",
        config,
    )

    sell_charges = calculate_charges(
        executed_sell,
        quantity,
        "SELL",
        config,
    )

    buy_value = executed_buy * quantity

    sell_value = executed_sell * quantity

    gross_profit = (
        exit_price - entry_price
    ) * quantity

    slippage_cost = (

        (executed_buy - entry_price)

        + (exit_price - executed_sell)

    ) * quantity

    transaction_charges = (
        buy_charges["total"]
        + sell_charges["total"]
    )

    total_cost = (
        transaction_charges
        + slippage_cost
    )

    net_profit = gross_profit - total_cost

    invested_amount = (
        buy_value + buy_charges["total"]
    )

    net_exit_value = (
        sell_value - sell_charges["total"]
    )

    return {

        "executed_buy_price": executed_buy,

        "executed_sell_price": executed_sell,

        "invested_amount": invested_amount,

        "net_exit_value": net_exit_value,

        "gross_profit": gross_profit,

        "net_profit": net_profit,

        "buy_charges": buy_charges,

        "sell_charges": sell_charges,

        "transaction_charges": transaction_charges,

        "slippage_cost": slippage_cost,

        "total_cost": total_cost,

        "net_return_pct": (
            net_profit / invested_amount * 100
        ),
    }
