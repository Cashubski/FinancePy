# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np

from financepy.utils.date import Date
from financepy.utils.global_types import BarrierTypes
from financepy.utils.global_types import OptionTypes
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.models.bs_barrier_option import barrier_option_value
from financepy.models.bs_barrier_option_mc import value_barrier_option_mc
from financepy.models.bs_european_analytic import european_value
from financepy.models.process_simulator import ProcessTypes
from financepy.models.process_simulator import GBMNumericalSchemeTypes
from financepy.products.equity.equity_barrier_option import EquityBarrierOption
from financepy.products.fx.fx_barrier_option import FXBarrierOption

# The MC value is compared with the analytic value, which applies the Broadie,
# Glasserman and Kou shift for num_obs_per_year discrete observations. Each
# tolerance is four standard errors of the MC estimator, the standard error
# being measured across ten seeds at the path count used here. The seed is
# fixed so the asserted values are reproducible.

r = 0.05
q = 0.02
volatility = 0.20
k = 100.0
num_paths = 50000
seed = 42

process_type = ProcessTypes.GBM_PROCESS
scheme = GBMNumericalSchemeTypes.ANTITHETIC

value_dt = Date(1, 1, 2015)
model = BlackScholes(volatility)
discount_curve = FlatDiscountCurve(value_dt, r)  # also the FX domestic curve
dividend_curve = FlatDiscountCurve(value_dt, q)  # also the FX foreign curve


def mc_value(t, barrier_type, b, s, num_obs_per_year):
    model_params = (s, r - q, volatility, scheme)
    return value_barrier_option_mc(
        t, k, barrier_type, b, s, r, process_type, model_params, num_obs_per_year, num_paths, seed
    )


def analytic_value(t, barrier_type, b, s, num_obs_per_year):
    return barrier_option_value(
        k, b, t, s, np.exp(-r * t), np.exp(-q * t), volatility, barrier_type.value, num_obs_per_year
    )


def assert_within(value, expected, std_err):
    tol = 4.0 * std_err
    assert abs(value - expected) < tol, (
        f"value={value:.5f}, expected={expected:.5f}, "
        f"diff={value - expected:+.5f}, tol={tol:.4f}"
    )


########################################################################################


def test_three_month_daily_monitoring_matches_analytic():
    # 252 observations a year over 0.25 years is 63 barrier observations.
    # Before the fix the simulator took int(0.25 * 63 + 0.5) = 16 steps and
    # returned 3.162 against the analytic 3.070, six standard errors high.
    t = 0.25
    value = mc_value(t, BarrierTypes.UP_AND_OUT_CALL, 120.0, 100.0, 252)
    expected = analytic_value(t, BarrierTypes.UP_AND_OUT_CALL, 120.0, 100.0, 252)
    assert_within(value, expected, 0.016)


def test_two_year_weekly_monitoring_matches_analytic():
    # 52 observations a year over 2 years is 104 barrier observations.
    # Before the fix the simulator took int(2 * 104 + 0.5) = 208 steps and
    # returned 0.972 against the analytic 1.025, six standard errors low.
    t = 2.0
    value = mc_value(t, BarrierTypes.DOWN_AND_OUT_PUT, 80.0, 100.0, 52)
    expected = analytic_value(t, BarrierTypes.DOWN_AND_OUT_PUT, 80.0, 100.0, 52)
    assert_within(value, expected, 0.0085)


def test_one_day_expiry_takes_one_step():
    # 100 observations a year over one day rounds to no step at all, so the
    # terminal price was the spot and the value 0.0 against the analytic 0.4217.
    # One step to expiry is now taken.
    t = 1.0 / 365.0
    value = mc_value(t, BarrierTypes.UP_AND_OUT_CALL, 120.0, 100.0, 100)
    expected = analytic_value(t, BarrierTypes.UP_AND_OUT_CALL, 120.0, 100.0, 100)
    assert_within(value, expected, 0.0012)


def test_knocked_in_call_is_vanilla_call():
    # Spot 105 is below the barrier 110, so the down-and-in call is a vanilla
    # call worth 7.536. Before the fix this branch simulated one step a year,
    # took no step over 0.25 years and returned the discounted intrinsic 4.938.
    t = 0.25
    s = 105.0
    value = mc_value(t, BarrierTypes.DOWN_AND_IN_CALL, 110.0, s, 252)
    expected = european_value(s, t, k, r, q, volatility, OptionTypes.EUROPEAN_CALL.value)
    assert_within(value, expected, 0.0153)


def test_knocked_in_put_is_vanilla_put():
    # Spot 105 is above the barrier 100, so the up-and-in put is a vanilla put
    # worth 5.610. Before the fix two whole-year steps were taken over 1.5
    # years and the value was 6.488.
    t = 1.5
    s = 105.0
    value = mc_value(t, BarrierTypes.UP_AND_IN_PUT, 100.0, s, 52)
    expected = european_value(s, t, k, r, q, volatility, OptionTypes.EUROPEAN_PUT.value)
    assert_within(value, expected, 0.0215)


########################################################################################


def test_equity_barrier_option_value_mc_three_months():
    # Before the fix 3.163 against the analytic 3.075.
    expiry_dt = Date(1, 4, 2015)
    option = EquityBarrierOption(expiry_dt, k, BarrierTypes.UP_AND_OUT_CALL, 120.0, 252)
    value = option.value(value_dt, 100.0, discount_curve, dividend_curve, model)
    value_mc = option.value_mc(
        value_dt, 100.0, discount_curve, dividend_curve, model, 252, num_paths, seed
    )
    assert_within(value_mc, value, 0.0157)


def test_fx_barrier_option_value_mc_two_years():
    # Before the fix 0.595 against the analytic 0.653.
    expiry_dt = Date(1, 1, 2017)
    option = FXBarrierOption(
        expiry_dt, k, "USDJPY", BarrierTypes.UP_AND_OUT_CALL, 120.0, 52, "USD", 1.0
    )
    value = option.value(value_dt, 100.0, discount_curve, dividend_curve, model)
    value_mc = option.value_mc(
        value_dt, 100.0, discount_curve, dividend_curve, model, 52, num_paths, seed
    )
    assert_within(value_mc, value, 0.0082)
