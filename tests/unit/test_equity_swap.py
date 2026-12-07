# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import math

import pytest

from financepy.utils.date import Date
from financepy.utils.calendar import CalendarTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.day_count import DayCount, DayCountTypes
from financepy.utils.calendar import DateGenRuleTypes
from financepy.utils.calendar import BusDayAdjustTypes
from financepy.utils.global_types import SwapTypes, ReturnTypes
from financepy.utils.global_vars import ONE_MILLION

from financepy.products.equity.equity_swap import EquitySwap
from financepy.products.equity.equity_swap_leg import EquitySwapLeg

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.utils.error import FinError

########################################################################################


def test_equity_swap_at_inception():

    effective_dt = Date(13, 2, 2018)
    maturity_dt = effective_dt.add_months(24)

    leg_type = SwapTypes.RECEIVE
    freq_type = FrequencyTypes.SEMI_ANNUAL
    dc_type = DayCountTypes.THIRTY_360_BOND
    return_type = ReturnTypes.TOTAL_RETURN
    notional = ONE_MILLION
    calendar_type = CalendarTypes.TARGET
    bus_day_adjust_type = BusDayAdjustTypes.FOLLOWING
    date_gen_rule_type = DateGenRuleTypes.BACKWARD
    payment_lag = 0
    rate_spread = 0

    stock_price = 130.0
    stock_qty = notional / stock_price
    discount_rate = 0.05
    dividend_rate = 0.00

    discount_curve = FlatDiscountCurve(effective_dt, discount_rate)
    dividend_curve = FlatDiscountCurve(effective_dt, dividend_rate)

    index_curve = discount_curve

    equity_swap = EquitySwap(
        effective_dt,
        maturity_dt,
        leg_type,
        freq_type,
        dc_type,
        stock_price,
        stock_qty,
        payment_lag,
        return_type,
        freq_type,
        dc_type,
        rate_spread,
        payment_lag,
        calendar_type,
        bus_day_adjust_type,
        date_gen_rule_type,
    )

    value = equity_swap.value(
        effective_dt, discount_curve, index_curve, dividend_curve
    )

    assert round(value, 0) == 0.0


########################################################################################


def test_equity_swap_not_in_inception():

    # According to http://www-2.rotman.utoronto.ca/~hull/technicalnotes/TechnicalNote19.pdf
    # We can engineer a price to which the equity and float leg balance each other. This is
    # relatively easy for a single period swap.

    effective_dt = Date(13, 2, 2018)
    value_dt = effective_dt.add_months(6)
    maturity_dt = effective_dt.add_months(12)

    leg_type = SwapTypes.RECEIVE
    freq_type = FrequencyTypes.ANNUAL
    dc_type = DayCountTypes.THIRTY_360_BOND
    return_type = ReturnTypes.TOTAL_RETURN
    notional = ONE_MILLION
    calendar_type = CalendarTypes.TARGET
    bus_day_adjust_type = BusDayAdjustTypes.FOLLOWING
    date_gen_rule_type = DateGenRuleTypes.BACKWARD
    payment_lag = 0
    rate_spread = 0

    stock_strike = 125.0
    stock_qty = notional / stock_strike
    discount_rate = 0.05
    dividend_rate = 0.00

    discount_curve = FlatDiscountCurve(value_dt, discount_rate)
    dividend_curve = FlatDiscountCurve(value_dt, dividend_rate)

    index_curve = discount_curve

    # Rate determined at last reset date, from that date to maturity
    index_curve_first = FlatDiscountCurve(effective_dt, discount_rate)
    index_alpha_first = DayCount(dc_type).year_frac(effective_dt, maturity_dt)[
        0
    ]
    first_fixing = (
        (
            index_curve_first.df(effective_dt)
            / index_curve_first.df(maturity_dt)
        )
        - 1.0
    ) / index_alpha_first

    # Rate between valuation date to maturity
    index_curve_period = FlatDiscountCurve(value_dt, discount_rate)
    index_alpha_period = DayCount(dc_type).year_frac(value_dt, maturity_dt)[0]
    period_fixing = (
        (index_curve_period.df(value_dt) / index_curve_period.df(maturity_dt))
        - 1.0
    ) / index_alpha_period

    # This is the price at which abs_value(equity leg) == abs_value(float leg)
    stock_price = (
        stock_strike
        * (1 + first_fixing * index_alpha_first)
        / (1 + period_fixing * index_alpha_period)
    )

    equity_swap = EquitySwap(
        effective_dt,
        maturity_dt,
        leg_type,
        freq_type,
        dc_type,
        stock_strike,
        stock_qty,
        payment_lag,
        return_type,
        freq_type,
        dc_type,
        rate_spread,
        payment_lag,
        calendar_type,
        bus_day_adjust_type,
        date_gen_rule_type,
    )

    value = equity_swap.value(
        value_dt,
        discount_curve,
        index_curve,
        dividend_curve,
        stock_price,
        first_fixing,
    )

    assert abs(value) < 1e-8


########################################################################################


def test_equity_swap_with_dividends():

    effective_dt = Date(13, 2, 2018)
    maturity_dt = effective_dt.add_months(24)

    leg_type = SwapTypes.RECEIVE
    freq_type = FrequencyTypes.SEMI_ANNUAL
    dc_type = DayCountTypes.THIRTY_360_BOND
    return_type = ReturnTypes.TOTAL_RETURN
    notional = ONE_MILLION
    calendar_type = CalendarTypes.TARGET
    bus_day_adjust_type = BusDayAdjustTypes.FOLLOWING
    date_gen_rule_type = DateGenRuleTypes.BACKWARD
    payment_lag = 0

    stock_price = 130.0
    stock_qty = notional / stock_price
    discount_rate = 0.05
    dividend_rate = 0.02
    index_rate = 0.03

    discount_curve = FlatDiscountCurve(effective_dt, discount_rate)
    dividend_curve = FlatDiscountCurve(effective_dt, dividend_rate)
    index_curve = FlatDiscountCurve(effective_dt, index_rate)

    equity_swap_leg = EquitySwapLeg(
        effective_dt,
        maturity_dt,
        leg_type,
        freq_type,
        dc_type,
        stock_price,
        stock_qty,
        payment_lag,
        return_type,
        calendar_type,
        bus_day_adjust_type,
        date_gen_rule_type,
    )

    value_higher_disc = equity_swap_leg.value(
        effective_dt,
        discount_curve,
        discount_curve,
    )

    value_with_divs = equity_swap_leg.value(
        effective_dt,
        discount_curve,
        index_curve,
        dividend_curve,
        stock_price,
    )

    assert abs(value_with_divs - value_higher_disc) < 1e-8


def test_equity_leg_in_progress_period_uses_current_and_reset_prices():
    effective_dt = Date(1, 1, 2026)
    value_dt = Date(1, 7, 2026)
    maturity_dt = Date(1, 1, 2027)
    reset_price = 100.0
    current_price = 120.0
    quantity = 1000.0
    discount_rate = 0.05

    discount_curve = FlatDiscountCurve(value_dt, discount_rate)
    dividend_curve = FlatDiscountCurve(value_dt, 0.0)
    leg = EquitySwapLeg(
        effective_dt,
        maturity_dt,
        SwapTypes.RECEIVE,
        FrequencyTypes.ANNUAL,
        DayCountTypes.ACT_365F,
        reset_price,
        quantity,
    )

    actual = leg.value(
        value_dt,
        discount_curve,
        discount_curve,
        dividend_curve,
        current_price,
    )

    forward_growth = (
        discount_curve.df(value_dt) / discount_curve.df(maturity_dt)
    )
    expected = quantity * (
        current_price * forward_growth - reset_price
    ) * discount_curve.df(maturity_dt) / discount_curve.df(value_dt)

    assert abs(actual - expected) < 1e-8


def test_equity_leg_requires_fixing_for_later_in_progress_reset_period():
    effective_dt = Date(1, 1, 2025)
    value_dt = Date(1, 3, 2026)
    maturity_dt = Date(1, 1, 2027)
    curve = FlatDiscountCurve(value_dt, 0.05)
    leg = EquitySwapLeg(
        effective_dt,
        maturity_dt,
        SwapTypes.RECEIVE,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_365F,
        100.0,
        1000.0,
    )

    with pytest.raises(FinError, match="Current price is required"):
        leg.value(value_dt, curve, curve, current_reset_price=105.0)

    with pytest.raises(FinError, match="Current reset price is required"):
        leg.value(value_dt, curve, curve, current_price=110.0)

    reset_price = 105.0
    leg.value(
        value_dt,
        curve,
        curve,
        current_price=110.0,
        current_reset_price=reset_price,
    )
    maturity_df = curve.df(leg.end_accd_dts[2])
    expected = (
        1000.0
        * (110.0 * curve.df(value_dt) / maturity_df - reset_price)
        * maturity_df
        / curve.df(value_dt)
    )

    assert leg.payment_pvs[2] == pytest.approx(expected)

    swap = EquitySwap(
        effective_dt,
        maturity_dt,
        SwapTypes.RECEIVE,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_365F,
        100.0,
        1000.0,
        rate_freq_type=FrequencyTypes.SEMI_ANNUAL,
        rate_dc_type=DayCountTypes.ACT_365F,
    )
    swap.value(
        value_dt,
        curve,
        curve,
        FlatDiscountCurve(value_dt, 0.0),
        first_fixing_rate=0.05,
        current_price=110.0,
        current_reset_price=reset_price,
    )

    assert swap.equity_leg.payment_pvs[2] == pytest.approx(expected)


def _forward_price(spot, value_dt, dt, index_rate, dividend_rate):
    return spot * math.exp((index_rate + dividend_rate) * (dt - value_dt) / 365.0)


def _expected_equity_leg(leg, value_dt, spot, reset_price, rates):
    discount_rate, index_rate, dividend_rate = rates
    pvs = []
    notionals = []
    for start_dt, end_dt, payment_dt in zip(
        leg.start_accd_dts, leg.end_accd_dts, leg.payment_dts
    ):
        if start_dt <= value_dt:
            start_price = reset_price
        else:
            start_price = _forward_price(
                spot, value_dt, start_dt, index_rate, dividend_rate
            )
        end_price = _forward_price(spot, value_dt, end_dt, index_rate, dividend_rate)
        df_payment = math.exp(-discount_rate * (payment_dt - value_dt) / 365.0)
        pvs.append(leg.quantity * (end_price - start_price) * df_payment)
        notionals.append(leg.quantity * start_price)
    return pvs, notionals


def _three_year_annual_leg():
    return EquitySwapLeg(
        Date(4, 1, 2027),
        Date(4, 1, 2030),
        SwapTypes.RECEIVE,
        FrequencyTypes.ANNUAL,
        DayCountTypes.ACT_365F,
        100.0,
        1000.0,
    )


@pytest.mark.parametrize(
    "value_dt, spot, reset_price",
    [
        (Date(4, 1, 2027), 100.0, 100.0),
        (Date(5, 7, 2027), 110.0, 100.0),
    ],
)
def test_equity_leg_future_periods_pay_fixed_quantity_forward_return(
    value_dt, spot, reset_price
):
    rates = (0.04, 0.06, 0.02)
    leg = _three_year_annual_leg()
    discount_curve = FlatDiscountCurve(value_dt, rates[0])
    index_curve = FlatDiscountCurve(value_dt, rates[1])
    dividend_curve = FlatDiscountCurve(value_dt, rates[2])

    actual = leg.value(
        value_dt,
        discount_curve,
        index_curve,
        dividend_curve,
        spot,
        reset_price,
    )

    expected_pvs, expected_notionals = _expected_equity_leg(
        leg, value_dt, spot, reset_price, rates
    )

    assert len(expected_pvs) == 3
    assert leg.payment_pvs == pytest.approx(expected_pvs, rel=1e-12)
    assert actual == pytest.approx(sum(expected_pvs), rel=1e-12)
    assert leg.last_notionals == pytest.approx(expected_notionals, rel=1e-12)


def test_equity_swap_with_matching_index_curve_and_no_dividends_is_worth_zero():
    effective_dt = Date(4, 1, 2027)
    maturity_dt = Date(4, 1, 2030)
    curve = FlatDiscountCurve(effective_dt, 0.05)
    no_dividends = FlatDiscountCurve(effective_dt, 0.0)
    spot = 100.0

    for rate_freq_type in (FrequencyTypes.ANNUAL, FrequencyTypes.QUARTERLY):
        swap = EquitySwap(
            effective_dt,
            maturity_dt,
            SwapTypes.RECEIVE,
            FrequencyTypes.ANNUAL,
            DayCountTypes.ACT_365F,
            spot,
            1000.0,
            rate_freq_type=rate_freq_type,
            rate_dc_type=DayCountTypes.ACT_365F,
        )

        assert abs(swap.value(effective_dt, curve, curve, no_dividends)) < 1e-6


def test_equity_swap_rate_leg_accrues_on_forward_notionals():
    effective_dt = Date(4, 1, 2027)
    maturity_dt = Date(4, 1, 2030)
    rates = (0.04, 0.06, 0.02)
    discount_curve = FlatDiscountCurve(effective_dt, rates[0])
    index_curve = FlatDiscountCurve(effective_dt, rates[1])
    dividend_curve = FlatDiscountCurve(effective_dt, rates[2])
    spot = 100.0
    quantity = 1000.0

    swap = EquitySwap(
        effective_dt,
        maturity_dt,
        SwapTypes.RECEIVE,
        FrequencyTypes.ANNUAL,
        DayCountTypes.ACT_365F,
        spot,
        quantity,
        rate_freq_type=FrequencyTypes.ANNUAL,
        rate_dc_type=DayCountTypes.ACT_365F,
    )

    actual = swap.value(effective_dt, discount_curve, index_curve, dividend_curve)

    equity_pvs, notionals = _expected_equity_leg(
        swap.equity_leg, effective_dt, spot, spot, rates
    )
    rate_leg_pv = 0.0
    for notional, start_dt, end_dt, payment_dt in zip(
        notionals,
        swap.equity_leg.start_accd_dts,
        swap.equity_leg.end_accd_dts,
        swap.equity_leg.payment_dts,
    ):
        index_growth = math.exp(rates[1] * (end_dt - start_dt) / 365.0)
        df_payment = math.exp(-rates[0] * (payment_dt - effective_dt) / 365.0)
        rate_leg_pv += notional * (index_growth - 1.0) * df_payment

    assert swap.rate_leg.notional_array == pytest.approx(notionals, rel=1e-12)
    assert actual == pytest.approx(sum(equity_pvs) - rate_leg_pv, rel=1e-9)
