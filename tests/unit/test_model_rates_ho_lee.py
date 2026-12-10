# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.curves.interpolator import InterpTypes
from financepy.models.rates_ho_lee import ModelRatesHoLee
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.helpers import times_from_dates
from financepy.utils.math import normcdf

ANCHOR_DT = Date(1, 6, 2026)
FLAT_RATE = 0.05
SIGMA = 0.01
KNOT_YEARS = [1, 2, 3, 5, 7, 10]

# zcb reads f(0, t1) from the curve as a one-sided difference over 1e-6 years.
# Rounding in that difference is about 1e-10 in the rate, and multiplied by a
# tenor of up to 30 years it moves the log price by a few 1e-9, so 1e-8 leaves
# a margin while being far below the errors this module used to have.
RTOL = 1e-8

# (t1, t2, short rate at t1)
CASES = [
    (1.0, 2.0, 0.05),
    (1.0, 2.0, 0.06),
    (2.0, 5.0, 0.05),
    (0.5, 10.0, 0.04),
    (0.25, 30.0, 0.07),
]


def flat_curve():
    return FlatDiscountCurve(ANCHOR_DT, FLAT_RATE, FrequencyTypes.CONTINUOUS)


def knot_curve(zero_rates):
    """Flat forward rates between knots at KNOT_YEARS from continuously
    compounded zero rates. Returns the curve with its knot times and dfs."""
    dates = [ANCHOR_DT.add_years(y) for y in KNOT_YEARS]
    times = times_from_dates(ANCHOR_DT, dates, DayCountTypes.ACT_365F)
    dfs = np.exp(-np.asarray(zero_rates) * times)
    return DiscountCurve(ANCHOR_DT, dates, dfs, InterpTypes.FLAT_FWD_RATES), times, dfs


def ho_lee_zcb(curve, fwd_rate, rt, t1, t2, sigma):
    """Ho-Lee bond price P(t1, t2) = A(t1, t2) exp(-(t2 - t1) rt) where
    ln A = ln(P(0, t2) / P(0, t1)) + (t2 - t1) f(0, t1) - sigma^2 t1 (t2 - t1)^2 / 2."""
    tau = t2 - t1
    log_a = np.log(curve.df_t(t2) / curve.df_t(t1)) + tau * fwd_rate - 0.5 * sigma**2 * t1 * tau**2
    return np.exp(log_a - tau * rt)


########################################################################################


@pytest.mark.parametrize("t1, t2, rt", CASES)
def test_zcb_flat_curve_zero_vol(t1, t2, rt):
    # With sigma = 0 on a flat curve the forward term cancels ln(P(0,t2)/P(0,t1))
    # exactly, so P(t1, t2) = exp(-rt (t2 - t1)) whatever the short rate rt is.
    model = ModelRatesHoLee(0.0)
    zcb = model.zcb(rt, t1, t2, flat_curve())
    assert zcb == pytest.approx(np.exp(-rt * (t2 - t1)), rel=RTOL)


@pytest.mark.parametrize("t1, t2, rt", CASES)
def test_zcb_flat_curve_closed_form(t1, t2, rt):
    curve = flat_curve()
    model = ModelRatesHoLee(SIGMA)
    zcb = model.zcb(rt, t1, t2, curve)
    assert zcb == pytest.approx(ho_lee_zcb(curve, FLAT_RATE, rt, t1, t2, SIGMA), rel=RTOL)
    # the convexity term makes the bond cheaper than the deterministic one
    assert zcb < np.exp(-rt * (t2 - t1))


def test_zcb_convexity_term():
    # Both prices share the same curve inputs, so their ratio isolates the
    # volatility term. p_fast carries it as sigma^2 t1 (t2 - t1) (t2 - t1 - dt) / 2
    # with dt = 1e-6, which is short of the closed form by
    # sigma^2 t1 (t2 - t1) dt / 2 = 3e-10 here, so 1e-9 covers it.
    curve = flat_curve()
    t1, t2, rt = 2.0, 5.0, 0.05
    ratio = ModelRatesHoLee(SIGMA).zcb(rt, t1, t2, curve) / ModelRatesHoLee(0.0).zcb(rt, t1, t2, curve)
    assert ratio == pytest.approx(np.exp(-0.5 * SIGMA**2 * t1 * (t2 - t1) ** 2), rel=1e-9)


@pytest.mark.parametrize("t2", [0.5, 1.0, 5.0, 10.0])
def test_zcb_at_time_zero_recovers_initial_curve(t2):
    # At t1 = 0 the convexity term vanishes and with rt = f(0, 0) the bond
    # price must be the initial discount factor P(0, t2) for any sigma. A knot
    # curve is used because FlatDiscountCurve floors times at 1e-12 in
    # _zero_to_df, so its df_t(0) is exp(-r 1e-12) rather than 1 and the
    # forward read over 1e-6 at t1 = 0 is then off by about 5e-8.
    curve, _, _ = knot_curve([FLAT_RATE] * len(KNOT_YEARS))
    assert curve.df_t(0.0) == 1.0
    model = ModelRatesHoLee(SIGMA)
    assert model.zcb(FLAT_RATE, 0.0, t2, curve) == pytest.approx(curve.df_t(t2), rel=RTOL)


def test_zcb_tends_to_initial_curve_as_t1_tends_to_zero():
    curve = flat_curve()
    model = ModelRatesHoLee(SIGMA)
    t2 = 10.0
    p0 = curve.df_t(t2)
    gaps = [abs(model.zcb(FLAT_RATE, t1, t2, curve) / p0 - 1.0) for t1 in (0.1, 0.01, 0.001)]
    # on a flat curve the gap is rt * t1 less the small convexity term, so it
    # shrinks tenfold with t1 and is about 4.5e-5 at t1 = 0.001
    assert gaps[0] > gaps[1] > gaps[2]
    assert gaps[2] < 1e-4


def test_zcb_non_flat_curve_uses_forward_rate_at_t1():
    # Flat forwards from a rising zero curve: between knots f(0, t1) is the
    # constant forward of that segment and differs from the zero rate to t1,
    # which separates the (t2 - t1) f(0, t1) term from ln(P(0,t2)/P(0,t1)).
    curve, times, dfs = knot_curve([0.030, 0.035, 0.040, 0.047, 0.052, 0.056])

    t1, t2, rt = 2.5, 7.3, 0.045
    k = 1  # t1 lies between the 2 year and 3 year knots
    assert times[k] < t1 < times[k + 1]
    fwd = np.log(dfs[k] / dfs[k + 1]) / (times[k + 1] - times[k])

    zcb = ModelRatesHoLee(SIGMA).zcb(rt, t1, t2, curve)
    assert zcb == pytest.approx(ho_lee_zcb(curve, fwd, rt, t1, t2, SIGMA), rel=RTOL)

    # the zero rate to t1 is about 3.8% against a 5% forward, so using it in
    # place of the forward would move the price by several per cent
    zero_rate = -np.log(curve.df_t(t1)) / t1
    assert abs(zcb / ho_lee_zcb(curve, zero_rate, rt, t1, t2, SIGMA) - 1.0) > 1e-2


def test_option_on_zcb_parity_and_closed_form():
    # option_on_zcb does not use zcb. It is the Ho-Lee case of the Hull-White
    # bond option formula with sigma_p = sigma (t_mat - t_exp) sqrt(t_exp).
    t_exp, t_mat, strike, face = 1.0, 3.0, 0.90, 1.0
    df_times = np.linspace(0.0, 5.0, 11)
    df_values = np.exp(-FLAT_RATE * df_times)
    values = ModelRatesHoLee(SIGMA).option_on_zcb(t_exp, t_mat, strike, face, df_times, df_values)

    p_exp, p_mat = np.exp(-FLAT_RATE * t_exp), np.exp(-FLAT_RATE * t_mat)
    assert values["call"] - values["put"] == pytest.approx(face * p_mat - strike * p_exp, abs=1e-14)

    sigma_p = SIGMA * (t_mat - t_exp) * np.sqrt(t_exp)
    h = np.log(face * p_mat / (strike * p_exp)) / sigma_p + 0.5 * sigma_p
    call = face * p_mat * normcdf(h) - strike * p_exp * normcdf(h - sigma_p)
    assert values["call"] == pytest.approx(call, rel=1e-12)
