# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.models.bs_european_analytic import (
    _secant_iv,
    european_value,
    implied_volatility,
    vega,
)
from financepy.utils.global_types import OptionTypes

CALL = OptionTypes.EUROPEAN_CALL.value
PUT = OptionTypes.EUROPEAN_PUT.value

# A 5y option at 100% volatility with K/S = 40. The Hallerbach start lies where
# the price function is flat in volatility, the secant solver fails and the
# result has to come from the bisection fallback.
S, T, K, R, Q, VOL = 100.0, 5.0, 4000.0, 0.03, 0.01, 1.0

# Both solvers stop on a volatility bracket or step of 1e-6. The bisection
# returns the midpoint of its final bracket, so within 5e-7 of the root; the
# secant converges superlinearly, so after a step below 1e-6 its remaining
# error is smaller than that step. Either solver also stops once the price is
# matched within 1e-10, which adds 1e-10 / vega to the volatility error: 1.3e-12
# for the option above (vega 75) and at most 1e-7 in the random sample below,
# whose vega floor is 1e-3. The rounding of the input price adds under 1e-7
# more (see the round-trip test), so the volatility error is bounded by 7e-7.
# The repricing error is at most that times vega, and vega is below
# s * sqrt(t) / sqrt(2 pi) = 126 for t <= 10, so 7e-7 * 126 = 8.8e-5 < 1e-4.
VOL_TOL = 1.0e-6
PRICE_TOL = 1.0e-4

########################################################################################


@pytest.mark.parametrize("opt_type", [CALL, PUT])
def test_far_otm_long_dated_option_recovers_volatility(opt_type):
    """Far OTM call (price 18.65) and its ITM put twin (price 3366.36), which is
    converted to the same call by put-call parity inside implied_volatility.
    Before the fix both returned NaN: the secant solver reported failure with
    NaN and the fastmath-compiled caller never saw it, so the bisection
    fallback did not run. Observed: |iv - 1| = 6.2e-8, repricing error 4.7e-6."""

    price = european_value(S, T, K, R, Q, VOL, opt_type)

    iv = implied_volatility(S, T, K, R, Q, price, opt_type)

    assert np.isfinite(iv)
    assert iv == pytest.approx(VOL, abs=VOL_TOL)
    assert european_value(S, T, K, R, Q, iv, opt_type) == pytest.approx(price, abs=PRICE_TOL)


########################################################################################


def test_secant_failure_is_signalled_by_a_negative_value():
    """_secant_iv must report failure with a negative value, not NaN: its caller
    is compiled with fastmath, under which a NaN test on the result is optimised
    away. From a start of 30% the price function is flat for this option (it is
    worth 2.8e-6 there), so the first two secant steps overshoot to volatilities
    of 63532 and 12458, where the price is saturated at its upper bound of 95.12
    and both residuals equal 76.47; the solver then meets q1 == q0 and gives up
    on its third iteration."""

    price = european_value(S, T, K, R, Q, VOL, CALL)

    sigma = _secant_iv(0.3, S, T, K, R, Q, price, CALL, 1.0e-6, 1.0e-10, 50)

    assert np.isfinite(sigma)
    assert sigma < 0.0


########################################################################################


def test_random_round_trip_has_no_nan_and_reprices():
    """Seeded sample of 500 options with expiries from one day to ten years,
    volatilities from 1% to 300% and strikes within four standard deviations of
    the forward, keeping the 498 whose price identifies the volatility: price
    above 1e-6, vega above 1e-3 and price below 5e5. Without the vega floor the
    sample reaches K/S near 1e-12, where vega is 1e-10 and every volatility
    reprices within 1e-10, so the root found need not be the input. The price
    cap keeps one ulp of the price, which the put-call parity conversion of a
    deep ITM put passes on to the OTM price, below 6e-11, so the rounding of
    the price adds under 1e-7 to the volatility error as well. Before the fix
    10 of the 498 returned NaN: expiries 0.55 to 7.6 years, volatility 93% to
    270%, K/S from 11 to 1e5, eight calls worth 0.8 to 69 and two puts worth
    7.9e4 to 4.7e5. Observed: worst |iv - vol| 2.8e-7, worst repricing error
    2.0e-5; over 41 seeds the worst |iv - vol| is 3.0e-7."""

    rng = np.random.default_rng(12345)
    n = 500
    s = 100.0

    t = 10.0 ** rng.uniform(-2.5, 1.0, n)
    vol = 10.0 ** rng.uniform(-2.0, np.log10(3.0), n)
    r = rng.uniform(-0.02, 0.10, n)
    q = rng.uniform(0.0, 0.08, n)
    k = s * np.exp((r - q) * t + rng.uniform(-4.0, 4.0, n) * vol * np.sqrt(t))
    opt_type = np.where(rng.random(n) < 0.5, CALL, PUT)

    price = european_value(s, t, k, r, q, vol, opt_type)

    # Keep the cases whose price identifies the volatility: a price at the level
    # of floating-point noise or a vega below 1e-3 carries no information, and
    # above 5e5 one ulp of the price would exceed the solvers' price criterion.
    keep = (price > 1.0e-6) & (vega(s, t, k, r, q, vol, opt_type) > 1.0e-3) & (price < 5.0e5)
    t, k, r, q, vol, opt_type, price = (x[keep] for x in (t, k, r, q, vol, opt_type, price))
    assert len(price) > 400

    iv = implied_volatility(s, t, k, r, q, price, opt_type)

    assert np.isfinite(iv).all()
    assert np.abs(iv - vol).max() < VOL_TOL

    reprice = european_value(s, t, k, r, q, iv, opt_type)

    assert np.abs(reprice - price).max() < PRICE_TOL
