# ============================================================================
# FINANCEPY EXAMPLES - EquityVolatilitySwap
# ============================================================================
#
# Copyright (C) 2018-2026 Dominic O'Kane
#
# This example demonstrates the valuation of an equity volatility swap using
# static option replication of the underlying variance swap combined with a
# convexity adjustment for stochastic volatility (Demeterfi et al. 1999;
# Brockhaus and Long 2000).
#
# ============================================================================

import numpy as np

from financepy.utils.date import Date
from financepy.market.volatility.equity_vol_curve import EquityVolCurve
from financepy.products.equity.equity_variance_swap import EquityVarianceSwap
from financepy.products.equity.equity_volatility_swap import EquityVolatilitySwap
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve


def vol_skew(k, atm_vol, atm_k, skew):
    """Simple linear implied-volatility skew."""
    return atm_vol + skew * (k - atm_k)


start_dt = Date(20, 3, 2018)
value_dt = Date(20, 3, 2018)
tenor = "3M"

stock_price = 100.0
r = 0.05
q = 0.01
t = 0.25

discount_curve = FlatDiscountCurve(value_dt, r)
dividend_curve = FlatDiscountCurve(value_dt, q)

strikes = np.linspace(50.0, 160.0, 23)
vols = vol_skew(strikes, 0.20, 100.0, -0.0015)
vol_curve = EquityVolCurve(strikes, vols, stock_price, t, r, q)

var_swap = EquityVarianceSwap(start_dt, tenor, 0.20**2)
vol_swap = EquityVolatilitySwap(start_dt, tenor, 0.20, notional=1_000_000.0)

fair_var = var_swap.fair_strike(
    value_dt, stock_price, dividend_curve, vol_curve, 12, 12, 5.0, discount_curve
)
print(f"Fair variance strike        : {fair_var:.6f} (sqrt = {np.sqrt(fair_var):.6f})")

for nu in [0.0, 0.25, 0.50, 0.75]:
    fair_vol = vol_swap.fair_strike(
        value_dt,
        stock_price,
        dividend_curve,
        vol_curve,
        12,
        12,
        5.0,
        discount_curve,
        vol_of_vol=nu,
    )
    print(f"Fair vol strike (nu={nu:4.2f})  : {fair_vol:.6f}")
