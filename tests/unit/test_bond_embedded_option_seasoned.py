import numpy as np

from financepy.utils.date import Date
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.day_count import DayCountTypes
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.bonds.bond_embedded_option import BondEmbeddedOption
from financepy.models.hw_tree import HWTree
from financepy.models.bk_tree import BKTree

########################################################################################

issue_dt = Date(15, 6, 2020)
maturity_dt = Date(15, 6, 2030)
freq_type = FrequencyTypes.SEMI_ANNUAL
dc_type = DayCountTypes.ACT_ACT_ICMA

# Three of the seven annual exercise dates are before settlement
exercise_dts = [Date(15, 6, y) for y in range(2023, 2030)]
settle_dt = Date(20, 8, 2025)
discount_curve = FlatDiscountCurve(settle_dt, 0.04)

num_time_steps = 100

########################################################################################


def _value_full_and_remaining(coupon, call_prices, put_prices, model):
    """Value the bond with the full exercise schedule and with only the
    exercise dates after settlement. Both must give the same price."""

    call_dts = exercise_dts if len(call_prices) > 0 else []
    put_dts = exercise_dts if len(put_prices) > 0 else []

    full = BondEmbeddedOption(
        issue_dt, maturity_dt, coupon, freq_type, dc_type,
        call_dts, call_prices, put_dts, put_prices,
    )

    live_calls = [i for i, dt in enumerate(call_dts) if dt > settle_dt]
    live_puts = [i for i, dt in enumerate(put_dts) if dt > settle_dt]

    remaining = BondEmbeddedOption(
        issue_dt, maturity_dt, coupon, freq_type, dc_type,
        [call_dts[i] for i in live_calls], call_prices[live_calls],
        [put_dts[i] for i in live_puts], put_prices[live_puts],
    )

    v_full = full.value(settle_dt, discount_curve, model)
    v_remaining = remaining.value(settle_dt, discount_curve, model)
    return v_full, v_remaining


########################################################################################


def test_seasoned_call_schedule_keeps_prices_with_dates():

    call_prices = np.array([103.0, 102.5, 102.0, 101.5, 101.0, 100.5, 100.0])
    put_prices = np.array([])

    for model in [HWTree(0.01, 0.05, num_time_steps),
                  BKTree(0.2, 0.05, num_time_steps)]:
        v_full, v_remaining = _value_full_and_remaining(
            0.06, call_prices, put_prices, model
        )
        assert abs(v_full[0] - v_remaining[0]) < 1e-10
        assert abs(v_full[1] - v_remaining[1]) < 1e-10


########################################################################################


def test_seasoned_put_schedule_keeps_prices_with_dates():

    call_prices = np.array([])
    put_prices = np.array([95.0, 96.0, 97.0, 98.0, 99.0, 99.5, 100.0])

    for model in [HWTree(0.01, 0.05, num_time_steps),
                  BKTree(0.2, 0.05, num_time_steps)]:
        v_full, v_remaining = _value_full_and_remaining(
            0.02, call_prices, put_prices, model
        )
        assert abs(v_full[0] - v_remaining[0]) < 1e-10
        assert abs(v_full[1] - v_remaining[1]) < 1e-10
