# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

"""Analytic barrier options at very low and zero volatility.

The Reiner-Rubinstein formulae contain (H / S) ** (2 lambda) with
lambda = (r - q + v ** 2 / 2) / v ** 2, multiplied by a normal CDF. Below a few
tenths of a percent of volatility the power overflows while the CDF
underflows, and inf * 0 gave NaN for the UP types when r > q, for the DOWN
types when q > r, and for both at zero volatility. Before that point the same
products were finite but wrong, because 0.5 * (1 + erf(x / sqrt 2)) loses all
relative precision below x of about -8 while the power is of order 1e13 to
1e83. The products are formed in log space, so the values agree with a
50-digit evaluation of the formulae and tend to the deterministic
zero-volatility limit."""

import numpy as np
import pytest
from scipy.special import ndtr

from financepy.utils.date import Date
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.products.equity.equity_barrier_option import EquityBarrierOption
from financepy.products.fx.fx_barrier_option import FXBarrierOption
from financepy.products.fx.fx_vanilla_option import FXVanillaOption
from financepy.utils.global_types import BarrierTypes
from financepy.utils.global_types import OptionTypes

value_dt = Date(1, 1, 2015)
expiry_dt = Date(1, 1, 2016)
t_exp = 1.0
spot = 100.0
num_obs_per_year = 252

# (barrier type, strike, barrier, value at 20% vol with r = 5%, q = 2%). The
# barrier is first beyond the strike and then between spot and strike, so that
# both branches of every type's formula are exercised. Values pinned before
# the change to log-space evaluation.
CASES = [
    (BarrierTypes.UP_AND_OUT_CALL, 100.0, 120.0, 1.280122212806237),
    (BarrierTypes.UP_AND_IN_CALL, 100.0, 120.0, 7.946883295347799),
    (BarrierTypes.UP_AND_OUT_PUT, 100.0, 110.0, 5.008571377109385),
    (BarrierTypes.UP_AND_IN_PUT, 100.0, 110.0, 1.321509250440533),
    (BarrierTypes.DOWN_AND_OUT_CALL, 100.0, 80.0, 9.15142359621704),
    (BarrierTypes.DOWN_AND_IN_CALL, 100.0, 80.0, 0.07558191193699604),
    (BarrierTypes.DOWN_AND_OUT_PUT, 100.0, 90.0, 0.1997365080979332),
    (BarrierTypes.DOWN_AND_IN_PUT, 100.0, 90.0, 6.130344119451985),
    (BarrierTypes.UP_AND_OUT_CALL, 110.0, 105.0, 0.0),
    (BarrierTypes.UP_AND_IN_CALL, 110.0, 105.0, 5.188581753780163),
    (BarrierTypes.UP_AND_OUT_PUT, 110.0, 105.0, 5.3781340311085515),
    (BarrierTypes.UP_AND_IN_PUT, 110.0, 105.0, 6.425817087074634),
    (BarrierTypes.DOWN_AND_OUT_CALL, 90.0, 95.0, 7.662689379643325),
    (BarrierTypes.DOWN_AND_IN_CALL, 90.0, 95.0, 7.461018691380396),
    (BarrierTypes.DOWN_AND_OUT_PUT, 90.0, 95.0, 0.0),
    (BarrierTypes.DOWN_AND_IN_PUT, 90.0, 95.0, 2.714488945412473),
]

# (r, q, barrier type, strike, barrier) where the deterministic path crosses
# the barrier: r = 10%, q = 0 takes the forward to 110.52 through the up
# barrier at 105, and r = 0, q = 10% takes it to 90.48 through the down
# barrier at 95.
HIT_CASES = [
    (0.10, 0.0, BarrierTypes.UP_AND_OUT_CALL, 100.0, 105.0),
    (0.10, 0.0, BarrierTypes.UP_AND_IN_CALL, 100.0, 105.0),
    (0.10, 0.0, BarrierTypes.UP_AND_OUT_PUT, 120.0, 105.0),
    (0.10, 0.0, BarrierTypes.UP_AND_IN_PUT, 120.0, 105.0),
    (0.0, 0.10, BarrierTypes.DOWN_AND_OUT_CALL, 80.0, 95.0),
    (0.0, 0.10, BarrierTypes.DOWN_AND_IN_CALL, 80.0, 95.0),
    (0.0, 0.10, BarrierTypes.DOWN_AND_OUT_PUT, 100.0, 95.0),
    (0.0, 0.10, BarrierTypes.DOWN_AND_IN_PUT, 100.0, 95.0),
]

# Low-volatility values that the old code returned finite but wrong: (barrier
# type, r, q, strike, barrier, vol, reference). The reference is a 50-digit
# evaluation of the same formulae (direct power times CDF, same monitoring
# shift and 1e-5 floor); the old value is in the comment.
CORRECTED_CASES = [
    (BarrierTypes.UP_AND_OUT_CALL, 0.10, 0.0, 100.0, 110.0, 0.01, 2.652935229528422),  # was 2.8206624
    (BarrierTypes.DOWN_AND_IN_CALL, 0.02, 0.05, 90.0, 95.0, 0.01, 0.09281582111611496),  # was 0.0572824
    (BarrierTypes.UP_AND_IN_PUT, 0.05, 0.02, 110.0, 105.0, 0.01, 0.1567495612307323),  # was 0.1649006
    (BarrierTypes.DOWN_AND_OUT_PUT, 0.0, 0.10, 100.0, 90.0, 0.02, 4.808785178160622),  # was 5.1718569
    (BarrierTypes.DOWN_AND_IN_PUT, 0.0, 0.10, 100.0, 90.0, 0.02, 4.707473119947263),  # was 4.3444014
    (BarrierTypes.UP_AND_OUT_PUT, 0.05, 0.02, 110.0, 103.0, 0.005, 3.152256161816824),  # was 3.3735763
    (BarrierTypes.UP_AND_IN_CALL, 0.05, 0.02, 100.0, 103.0, 0.003, 1.74731551028552),  # was 1.6906314
    (BarrierTypes.DOWN_AND_OUT_PUT, 0.0, 0.10, 100.0, 80.0, 0.05, 9.35899295878012),  # was 9.3589932304
]

########################################################################################


def _zero_vol_value(barrier_type, k, h, r, q):
    """Discounted payoff of the deterministic path S exp((r - q) t), which is
    monotone and so crosses the barrier iff the forward lies beyond it."""
    fwd = spot * np.exp((r - q) * t_exp)
    df = np.exp(-r * t_exp)
    name = barrier_type.name
    hit = fwd >= h if name.startswith("UP") else fwd <= h
    if name.endswith("CALL"):
        vanilla = max(fwd - k, 0.0) * df
    else:
        vanilla = max(k - fwd, 0.0) * df
    if "_IN_" in name:
        return vanilla if hit else 0.0
    return 0.0 if hit else vanilla


def _value(r, q, barrier_type, k, h, vol, stock_price=spot):
    option = EquityBarrierOption(expiry_dt, k, barrier_type, h, num_obs_per_year)
    discount_curve = FlatDiscountCurve(value_dt, r)
    dividend_curve = FlatDiscountCurve(value_dt, q)
    return option.value(value_dt, stock_price, discount_curve, dividend_curve, BlackScholes(vol))


########################################################################################


@pytest.mark.parametrize("vol", [1e-3, 0.0])
@pytest.mark.parametrize("barrier_type", list(BarrierTypes))
def test_low_vol_tends_to_deterministic_limit(barrier_type, vol):
    # Each type is priced in both strike/barrier configurations with r > q and
    # with q > r (no barrier hit) and in one scenario where the forward crosses
    # the barrier. At vol = 0.1% the forward is at least 18.8 standard
    # deviations from the strike and from the barrier in every case, so the
    # Black-Scholes time value is below 1e-70 and the only difference from the
    # discounted deterministic payoff is rounding, below 3e-14 on values up
    # to 12.7. On the old code the UP types with r > q and the DOWN types with
    # q > r were NaN at both volatilities.
    scenarios = [
        (r, q, k, h)
        for r, q in [(0.05, 0.02), (0.02, 0.05)]
        for case_type, k, h, _ in CASES
        if case_type == barrier_type
    ]
    scenarios += [(r, q, k, h) for r, q, case_type, k, h in HIT_CASES if case_type == barrier_type]
    assert len(scenarios) == 5

    for r, q, k, h in scenarios:
        value = _value(r, q, barrier_type, k, h, vol)
        expected = _zero_vol_value(barrier_type, k, h, r, q)
        assert np.isfinite(value), (r, q, k, h, value)
        assert abs(value - expected) < 1e-10, (r, q, k, h, value, expected)


@pytest.mark.parametrize("barrier_type, k, h, expected", CASES)
def test_normal_vol_unchanged(barrier_type, k, h, expected):
    # Log-space evaluation reproduces the values at 20% vol (differences are
    # below 1e-14).
    value = _value(0.05, 0.02, barrier_type, k, h, 0.20)
    assert abs(value - expected) < 1e-10


@pytest.mark.parametrize("barrier_type, r, q, k, h, vol, expected", CORRECTED_CASES)
def test_low_vol_finite_values_match_reference(barrier_type, r, q, k, h, vol, expected):
    # With the barrier within a few standard deviations of the forward and
    # 2 |r - q| sqrt(t) / vol above about 7, the reflection terms are of order
    # one but their CDF arguments are below -7, where 0.5 * (1 + erf(x / sqrt 2))
    # has relative error 2e-6 (x = -7), 2e-2 (x = -8) and is exactly 0 below
    # x = -8.4. The old code was therefore finite but off by 2.7e-7 (5% vol) to
    # 0.36 (2% vol) on these cases. The kernel now agrees with the 50-digit
    # references to 1.3e-13; 1e-9 leaves four orders of magnitude for platform
    # differences in exp(a + b) with a and b of order 200 and is 270 times
    # below the smallest of the old errors.
    value = _value(r, q, barrier_type, k, h, vol)
    assert abs(value - expected) < 1e-9, (value, expected)


@pytest.mark.parametrize(
    "barrier_type, r, q, level",
    [(BarrierTypes.DOWN_AND_IN_CALL, 0.02, 0.05, 95.0), (BarrierTypes.UP_AND_IN_PUT, 0.05, 0.02, 105.0)],
)
def test_knock_in_struck_at_barrier_matches_direct_evaluation(barrier_type, r, q, level):
    # With the strike at the barrier the monitoring shift puts the barrier
    # just inside the strike, so the price is the bare pair of reflection
    # terms s0 dq (H / S) ** (2 ll) N(y) - k df (H / S) ** (2 ll - 2) N(y - v sqrt t)
    # (arguments negated for the put). They are evaluated here directly in
    # plain floats with scipy's ndtr, which keeps its relative precision in
    # the tail: at 1% vol the power is about 1e13 and the CDF about 1e-16, so
    # each term (0.32 and 0.58) is accurate to about 1e-13 and their
    # difference (3.8e-4 and 7.1e-4) to about 1e-13 absolute. The old code
    # returned -0.0248 and -0.0110, negative prices for knock-in options.
    vol = 0.01
    df = np.exp(-r * t_exp)
    dq = np.exp(-q * t_exp)
    sigma_root_t = vol * np.sqrt(t_exp)
    ll = (r - q + 0.5 * vol**2) / vol**2
    shift = 0.5826 * vol / np.sqrt(num_obs_per_year)
    if barrier_type == BarrierTypes.DOWN_AND_IN_CALL:
        h, sign = level * np.exp(-shift), 1.0
    else:
        h, sign = level * np.exp(shift), -1.0
    y = np.log(h * h / (spot * level)) / sigma_root_t + ll * sigma_root_t
    expected = sign * (
        spot * dq * (h / spot) ** (2.0 * ll) * ndtr(sign * y)
        - level * df * (h / spot) ** (2.0 * ll - 2.0) * ndtr(sign * (y - sigma_root_t))
    )

    value = _value(r, q, barrier_type, level, level, vol)
    assert abs(value - expected) < 1e-12, (value, expected)


def test_array_spot_matches_scalar_at_low_vol():
    # The parallel array kernel goes through the same helpers.
    spots = np.array([90.0, 100.0, 110.0])
    values = _value(0.05, 0.02, BarrierTypes.UP_AND_OUT_CALL, 100.0, 120.0, 1e-3, spots)
    scalars = [_value(0.05, 0.02, BarrierTypes.UP_AND_OUT_CALL, 100.0, 120.0, 1e-3, s) for s in spots]
    assert np.all(np.isfinite(values))
    assert np.allclose(values, scalars, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("vol", [1e-3, 0.0])
def test_fx_barrier_in_plus_out_equals_vanilla_at_low_vol(vol):
    # Same kernel through FXBarrierOption. With the domestic rate above the
    # foreign rate the UP types were NaN. The forward (about 1.1335) lies
    # between the barriers, so each knock-in is zero and each knock-out is the
    # vanilla; at 30 or more standard deviations both pricers' normal CDFs
    # saturate exactly, so the knock-outs match FXVanillaOption to rounding
    # rather than to the 1e-7 of the two CDF approximations at normal
    # volatilities. (In plus out equals vanilla by construction in this
    # kernel; the check here is that the knock-in terms vanish and that the
    # FX wrapper prices finitely.)
    fx_value_dt = Date(1, 3, 2024)
    fx_expiry_dt = Date(1, 3, 2025)
    domestic_curve = FlatDiscountCurve(fx_value_dt, 0.05)
    foreign_curve = FlatDiscountCurve(fx_value_dt, 0.02)
    model = BlackScholes(vol)
    spot_fx_rate = 1.10
    strike = 1.10

    cases = [
        (BarrierTypes.UP_AND_IN_CALL, BarrierTypes.UP_AND_OUT_CALL, 1.20, OptionTypes.EUROPEAN_CALL),
        (BarrierTypes.UP_AND_IN_PUT, BarrierTypes.UP_AND_OUT_PUT, 1.20, OptionTypes.EUROPEAN_PUT),
        (BarrierTypes.DOWN_AND_IN_CALL, BarrierTypes.DOWN_AND_OUT_CALL, 1.00, OptionTypes.EUROPEAN_CALL),
        (BarrierTypes.DOWN_AND_IN_PUT, BarrierTypes.DOWN_AND_OUT_PUT, 1.00, OptionTypes.EUROPEAN_PUT),
    ]

    for knock_in, knock_out, barrier, opt_type in cases:
        values = [
            FXBarrierOption(
                fx_expiry_dt, strike, "EURUSD", barrier_type, barrier, num_obs_per_year, "USD"
            ).value(fx_value_dt, spot_fx_rate, domestic_curve, foreign_curve, model)
            for barrier_type in (knock_in, knock_out)
        ]
        vanilla = FXVanillaOption(fx_expiry_dt, strike, "EURUSD", opt_type, 1.0, "USD").value(
            fx_value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
        )["v"]

        assert np.all(np.isfinite(values)), (knock_in, values)
        assert abs(values[0]) < 1e-12, (knock_in, values[0])
        assert abs(values[1] - vanilla) < 1e-12, (knock_out, values[1], vanilla)
