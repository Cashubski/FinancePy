# ============================================================================
# FINANCEPY EXAMPLES - EquityAutocallable
# ============================================================================
#
# Copyright (C) 2018-2026 Dominic O'Kane
#
# Demonstrates:
#   * a three-year quarterly Phoenix note with memory coupons and a
#     continuously monitored knock-in at 60% of the initial price
#   * a classic autocall that pays the accumulated coupons only when called,
#     with a step-down autocall barrier and no call in the first year
#   * how the value changes with volatility
#
# The notes are valued on their start date by Monte Carlo under Black-Scholes.
# ============================================================================

import numpy as np

from financepy.utils.date import Date
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import KnockInTypes
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.products.equity.equity_autocallable import EquityAutocallable

start_dt = Date(1, 2, 2021)
maturity_dt = Date(1, 2, 2024)
stock_price = 100.0
discount_curve = FlatDiscountCurve(start_dt, 0.03)
dividend_curve = FlatDiscountCurve(start_dt, 0.01)

phoenix = EquityAutocallable(
    start_dt,
    maturity_dt,
    FrequencyTypes.QUARTERLY,
    coupon=0.02,
    autocall_barrier=1.0,
    coupon_barrier=0.7,
    memory=True,
    knock_in_barrier=0.6,
    knock_in_type=KnockInTypes.CONTINUOUS,
    notional=1_000_000.0,
)

# No call in the first year, then the autocall barrier steps down by 2.5%
# every quarter.
num_obs = len(phoenix.observation_dts)
step_down = [np.inf] * 4 + [1.0 - 0.025 * i for i in range(num_obs - 4)]

classic = EquityAutocallable(
    start_dt,
    maturity_dt,
    FrequencyTypes.QUARTERLY,
    coupon=0.025,
    autocall_barrier=step_down,
    memory=True,
    knock_in_barrier=0.6,
    notional=1_000_000.0,
)

print(phoenix)

for vol in [0.15, 0.25, 0.35]:
    model = BlackScholes(vol)
    for name, note in [("Phoenix", phoenix), ("Classic autocall", classic)]:
        result = note.value_mc(start_dt, stock_price, discount_curve, dividend_curve, model)
        print(f"vol {vol:.0%} {name:17s} value {result.value:12,.2f} +/- {result.std_err:8,.2f}")
