# Copyright (C) 2018-2026 Dominic O'Kane

import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.curves.inflation_index_curve import InflationIndexCurve
from financepy.products.rates.inflation_swap import (
    InflationSwap,
    InflationSwapTypes,
)
from financepy.utils.calendar import BusDayAdjustTypes, CalendarTypes
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import SwapTypes


def _build_cpi_curve(base_dt: Date, annual_infl: float, years: int = 12, lag_months: int = 3):
    """Build a monthly CPI curve growing at a constant annualised rate."""
    index_dts = [base_dt.add_months(m) for m in range(-lag_months - 1, years * 12 + 2)]
    base_cpi = 100.0
    index_vals = [
        base_cpi * ((1.0 + annual_infl) ** ((dt - base_dt) / 365.0))
        for dt in index_dts
    ]
    return InflationIndexCurve(index_dts, index_vals, lag_in_months=lag_months)


def test_zcis_par_rate_and_round_trip():
    """ZCIS fair rate matches analytical index ratio and prices to zero."""
    value_dt = Date(15, 1, 2025)
    effective_dt = Date(15, 1, 2025)
    discount_curve = FlatDiscountCurve(value_dt, 0.04)
    infl_curve = _build_cpi_curve(value_dt, annual_infl=0.025, lag_months=3)

    swap = InflationSwap(
        effective_dt,
        "5Y",
        SwapTypes.PAY,
        0.025,
        swap_type=InflationSwapTypes.ZERO_COUPON,
        dc_type=DayCountTypes.ACT_365F,
        notional=1_000_000.0,
        calendar_type=CalendarTypes.NONE,
        bus_day_adjust_type=BusDayAdjustTypes.NONE,
    )

    par = swap.fair_rate(value_dt, discount_curve, infl_curve)
    assert par == pytest.approx(0.025, abs=1e-4)

    par_swap = InflationSwap(
        effective_dt,
        "5Y",
        SwapTypes.PAY,
        par,
        swap_type=InflationSwapTypes.ZERO_COUPON,
        dc_type=DayCountTypes.ACT_365F,
        notional=1_000_000.0,
        calendar_type=CalendarTypes.NONE,
        bus_day_adjust_type=BusDayAdjustTypes.NONE,
    )
    assert par_swap.value(value_dt, discount_curve, infl_curve) == pytest.approx(
        0.0, abs=1e-8
    )


def test_yyis_par_rate_and_round_trip():
    """YYIS fair rate sets swap NPV to zero and matches annual inflation."""
    value_dt = Date(1, 3, 2025)
    effective_dt = Date(1, 3, 2025)
    discount_curve = FlatDiscountCurve(value_dt, 0.035)
    infl_curve = _build_cpi_curve(value_dt, annual_infl=0.03, lag_months=3)

    yyis = InflationSwap(
        effective_dt,
        "5Y",
        SwapTypes.PAY,
        0.02,
        swap_type=InflationSwapTypes.YEAR_ON_YEAR,
        freq_type=FrequencyTypes.ANNUAL,
        dc_type=DayCountTypes.ACT_365F,
        notional=2_000_000.0,
    )

    par = yyis.fair_rate(value_dt, discount_curve, infl_curve)
    assert par == pytest.approx(0.03, abs=5e-4)

    par_yyis = InflationSwap(
        effective_dt,
        "5Y",
        SwapTypes.PAY,
        par,
        swap_type=InflationSwapTypes.YEAR_ON_YEAR,
        freq_type=FrequencyTypes.ANNUAL,
        dc_type=DayCountTypes.ACT_365F,
        notional=2_000_000.0,
    )
    assert par_yyis.value(value_dt, discount_curve, infl_curve) == pytest.approx(
        0.0, abs=1e-8
    )


@pytest.mark.parametrize(
    "swap_type",
    [InflationSwapTypes.ZERO_COUPON, InflationSwapTypes.YEAR_ON_YEAR],
)
def test_pay_receive_symmetry(swap_type):
    """Receiving fixed produces the exact negative NPV of paying fixed."""
    value_dt = Date(10, 6, 2025)
    discount_curve = FlatDiscountCurve(value_dt, 0.04)
    infl_curve = _build_cpi_curve(value_dt, annual_infl=0.028, lag_months=3)

    pay_swap = InflationSwap(
        value_dt, "3Y", SwapTypes.PAY, 0.02, swap_type=swap_type, notional=1_000_000.0
    )
    rec_swap = InflationSwap(
        value_dt, "3Y", SwapTypes.RECEIVE, 0.02, swap_type=swap_type, notional=1_000_000.0
    )

    v_pay = pay_swap.value(value_dt, discount_curve, infl_curve)
    v_rec = rec_swap.value(value_dt, discount_curve, infl_curve)
    assert v_pay > 0.0
    assert v_rec == pytest.approx(-v_pay, rel=1e-12)


def test_midlife_and_maturity_valuation():
    """Mid-life valuation prices only remaining cashflows; at/after maturity NPV is 0."""
    start_dt = Date(1, 1, 2025)
    discount_curve_0 = FlatDiscountCurve(start_dt, 0.03)
    infl_curve = _build_cpi_curve(start_dt, annual_infl=0.025, lag_months=3)

    yyis = InflationSwap(
        start_dt,
        "3Y",
        SwapTypes.PAY,
        0.02,
        swap_type=InflationSwapTypes.YEAR_ON_YEAR,
        freq_type=FrequencyTypes.ANNUAL,
        calendar_type=CalendarTypes.NONE,
        bus_day_adjust_type=BusDayAdjustTypes.NONE,
    )

    # After 2 years, only the 3rd-year coupon remains
    mid_dt = Date(1, 1, 2027)
    discount_curve_mid = FlatDiscountCurve(mid_dt, 0.03)
    pv_mid = yyis.value(mid_dt, discount_curve_mid, infl_curve)
    assert np.isfinite(pv_mid)
    assert pv_mid > 0.0

    # At maturity, value is 0
    mat_dt = yyis.maturity_dt
    discount_curve_mat = FlatDiscountCurve(mat_dt, 0.03)
    assert yyis.value(mat_dt, discount_curve_mat, infl_curve) == 0.0
    assert yyis.value(start_dt, discount_curve_0, infl_curve) > pv_mid


def test_indexation_lag_effect():
    """Changing CPI indexation lag changes the effective index ratio when CPI is non-uniform."""
    start_dt = Date(1, 1, 2025)
    discount_curve = FlatDiscountCurve(start_dt, 0.03)

    # Accelerating CPI growth: later months grow faster than earlier months
    index_dts = [start_dt.add_months(m) for m in range(-6, 40)]
    index_vals = [100.0 + 0.1 * (i**1.4) for i in range(len(index_dts))]
    curve_lag0 = InflationIndexCurve(index_dts, index_vals, lag_in_months=0)
    curve_lag3 = InflationIndexCurve(index_dts, index_vals, lag_in_months=3)

    zcis = InflationSwap(
        start_dt,
        "2Y",
        SwapTypes.PAY,
        0.02,
        swap_type=InflationSwapTypes.ZERO_COUPON,
    )

    par0 = zcis.fair_rate(start_dt, discount_curve, curve_lag0)
    par3 = zcis.fair_rate(start_dt, discount_curve, curve_lag3)
    assert par0 != pytest.approx(par3, abs=1e-6)


def test_validation_errors():
    """Invalid swap parameters or post-maturity par-rate calls raise FinError."""
    start_dt = Date(1, 1, 2025)
    discount_curve = FlatDiscountCurve(start_dt, 0.03)
    infl_curve = _build_cpi_curve(start_dt, annual_infl=0.02, lag_months=3)

    with pytest.raises(FinError):
        InflationSwap(start_dt, "2Y", SwapTypes.PAY, 0.02, notional=-100.0)

    with pytest.raises(FinError):
        InflationSwap(start_dt, "2Y", SwapTypes.PAY, -1.0)

    with pytest.raises(FinError):
        InflationSwap(Date(1, 1, 2027), Date(1, 1, 2026), SwapTypes.PAY, 0.02)

    zcis = InflationSwap(start_dt, "1Y", SwapTypes.PAY, 0.02)
    mat_curve = FlatDiscountCurve(zcis.maturity_dt, 0.03)
    with pytest.raises(FinError):
        zcis.fair_rate(zcis.maturity_dt, mat_curve, infl_curve)
