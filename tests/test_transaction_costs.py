
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src/backtesting"),
)

from transaction_costs import (
    CostConfig,
    apply_slippage,
    calculate_charges,
    calculate_affordable_quantity,
    calculate_trade_costs,
)


class TestTransactionCosts(unittest.TestCase):

    def test_buy_slippage(self):

        self.assertAlmostEqual(
            apply_slippage(1000, "BUY"),
            1000.50,
        )

    def test_sell_slippage(self):

        self.assertAlmostEqual(
            apply_slippage(1000, "SELL"),
            999.50,
        )

    def test_buy_charges(self):

        charges = calculate_charges(
            1000, 20, "BUY"
        )

        self.assertAlmostEqual(
            charges["stt"], 20
        )

        self.assertAlmostEqual(
            charges["stamp_duty"], 3
        )

        self.assertEqual(
            charges["dp_charges"], 0
        )

    def test_sell_charges(self):

        charges = calculate_charges(
            1000, 20, "SELL"
        )

        self.assertEqual(
            charges["stamp_duty"], 0
        )

        self.assertAlmostEqual(
            charges["dp_charges"], 15.34
        )

    def test_affordable_quantity(self):

        quantity = calculate_affordable_quantity(
            20000, 1000
        )

        self.assertEqual(quantity, 19)

        price = apply_slippage(
            1000, "BUY"
        )

        charges = calculate_charges(
            price, quantity, "BUY"
        )

        self.assertLessEqual(
            price * quantity + charges["total"],
            20000,
        )

    def test_net_profit(self):

        result = calculate_trade_costs(
            1000, 1060, 20
        )

        self.assertAlmostEqual(
            result["gross_profit"], 1200
        )

        self.assertAlmostEqual(

            result["net_profit"],

            result["gross_profit"]
            - result["total_cost"],
        )

        self.assertAlmostEqual(

            result["net_profit"],

            result["net_exit_value"]
            - result["invested_amount"],
        )

    def test_zero_cost_configuration(self):

        config = CostConfig(

            brokerage_per_order=0,

            stt_buy_rate=0,

            stt_sell_rate=0,

            exchange_rate=0,

            sebi_rate=0,

            gst_rate=0,

            stamp_duty_rate=0,

            dp_charge=0,

            slippage_rate=0,
        )

        result = calculate_trade_costs(
            1000, 1060, 20, config
        )

        self.assertAlmostEqual(
            result["net_profit"], 1200
        )

    def test_invalid_configuration(self):

        with self.assertRaises(ValueError):

            CostConfig(slippage_rate=-0.01)


if __name__ == "__main__":
    unittest.main()
