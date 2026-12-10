import numpy as np
import pytest
from scipy.stats import norm, poisson

from financepy.models.bs_european_analytic import european_value
from financepy.models.merton_jump_diffusion import MertonJumpDiffusion
from financepy.utils.error import FinError
from financepy.utils.global_types import OptionTypes


def test_zero_jump_size_preserves_price_at_large_poisson_exposure():
    model = MertonJumpDiffusion(
        sigma=0.2,
        jump_intensity=800.0,
        jump_mean=0.0,
        jump_volatility=0.0,
        max_jumps=4000,
    )

    price = model.value(120.0, 1.0, 100.0, 0.03, 0.01, OptionTypes.EUROPEAN_CALL)
    expected = european_value(
        120.0,
        1.0,
        100.0,
        0.03,
        0.01,
        0.2,
        OptionTypes.EUROPEAN_CALL.value,
    )

    assert price == pytest.approx(expected, rel=1.0e-9)


###############################################################################
# Coverage of the Poisson mass when lambda * T is not small against max_jumps
###############################################################################

# sigma, jump_intensity, jump_mean, jump_volatility. The intensity is the
# upper bound calibrate() uses by default, so a 10y expiry gives
# lambda * T = 200, equal to the default max_jumps.
SIGMA, LAM, MU_J, DELTA_J = 0.2, 20.0, -0.05, 0.10
S, K, R, Q = 100.0, 100.0, 0.03, 0.0


def _merton_series_reference(s, t, k, r, q, sigma, lam, mu_j, delta_j, option_type):
    """Merton (1976) eq. (18): Poisson-weighted sum of Black-Scholes prices,
    built here from scipy.stats.poisson and scipy.stats.norm and summed until
    the Poisson weight past the mode has fallen below 1e-18."""

    kappa_j = np.exp(mu_j + 0.5 * delta_j * delta_j) - 1.0
    lambda_t = lam * t
    df = np.exp(-r * t)

    total = 0.0
    n = 0

    while True:
        weight = poisson.pmf(n, lambda_t)
        if n > lambda_t and weight < 1.0e-18:
            break

        sigma_n = np.sqrt(sigma * sigma + n * delta_j * delta_j / t)
        fwd = s * np.exp((r - q - lam * kappa_j) * t + n * (mu_j + 0.5 * delta_j * delta_j))
        d1 = (np.log(fwd / k) + 0.5 * sigma_n * sigma_n * t) / (sigma_n * np.sqrt(t))
        d2 = d1 - sigma_n * np.sqrt(t)

        if option_type == OptionTypes.EUROPEAN_CALL:
            value_n = fwd * norm.cdf(d1) - k * norm.cdf(d2)
        else:
            value_n = k * norm.cdf(-d2) - fwd * norm.cdf(-d1)

        total += weight * df * value_n
        n += 1

    return total


@pytest.mark.parametrize(
    "t, option_type",
    [
        (10.0, OptionTypes.EUROPEAN_CALL),
        (10.0, OptionTypes.EUROPEAN_PUT),
        (15.0, OptionTypes.EUROPEAN_CALL),
        (15.0, OptionTypes.EUROPEAN_PUT),
    ],
)
def test_default_max_jumps_captures_poisson_mass_at_large_exposure(t, option_type):
    """With the default max_jumps=200, lambda * T = 200 and 300. The series
    used to stop at n = 200 and return the truncated sum: 52.77 instead of
    65.30 for the 10y call and 3.7e-6 instead of 75.64 for the 15y call."""

    model = MertonJumpDiffusion(SIGMA, LAM, MU_J, DELTA_J)
    assert model.max_jumps == 200

    price = model.value(S, t, K, R, Q, option_type)
    expected = _merton_series_reference(S, t, K, R, Q, SIGMA, LAM, MU_J, DELTA_J, option_type)

    # The library normal CDF is Hull's polynomial, within 7.5e-8 of scipy's,
    # so the two sums can differ by up to about 1.5e-5 in price (4e-7
    # relative on the puts); in these cases they agree to 1.2e-8 relative.
    assert price == pytest.approx(expected, rel=1.0e-6)


def test_value_does_not_depend_on_max_jumps_once_mass_is_covered():
    """Raising max_jumps must not move a price: the default and a generous
    max_jumps stop at the same term."""

    model = MertonJumpDiffusion(SIGMA, LAM, MU_J, DELTA_J)
    model_big = MertonJumpDiffusion(SIGMA, LAM, MU_J, DELTA_J, max_jumps=5000)

    for t in (1.0, 10.0, 15.0):
        for option_type in (OptionTypes.EUROPEAN_CALL, OptionTypes.EUROPEAN_PUT):
            price = model.value(S, t, K, R, Q, option_type)
            price_big = model_big.value(S, t, K, R, Q, option_type)
            assert price == pytest.approx(price_big, rel=1.0e-14)


def test_converged_series_is_unchanged():
    """lambda * T = 20 stops at n = 59, well inside max_jumps = 200, so the
    adaptive bound does not touch the summation. Values pinned from master."""

    model = MertonJumpDiffusion(SIGMA, LAM, MU_J, DELTA_J)

    call = model.value(S, 1.0, K, R, Q, OptionTypes.EUROPEAN_CALL)
    put = model.value(S, 1.0, K, R, Q, OptionTypes.EUROPEAN_PUT)

    assert call == pytest.approx(21.86821779521781, rel=1.0e-12)
    assert put == pytest.approx(18.912771150034374, rel=1.0e-12)


def test_tolerance_below_summation_rounding_still_prices():
    """A poisson_tolerance below the rounding of the summed weights (a few
    1e-15 after 200 terms) can never be met by the stopping test, so the
    loop runs to its bound with the whole mass covered. That must give the
    converged price, not an error. Master already behaved this way; this
    guards against a convergence check after the loop, which rounding of
    the summed weights alone would trip."""

    for lam in (5.0, 20.0):
        model = MertonJumpDiffusion(SIGMA, lam, MU_J, DELTA_J)
        model_tight = MertonJumpDiffusion(SIGMA, lam, MU_J, DELTA_J, poisson_tolerance=1.0e-16)

        for option_type in (OptionTypes.EUROPEAN_CALL, OptionTypes.EUROPEAN_PUT):
            price = model.value(S, 1.0, K, R, Q, option_type)
            price_tight = model_tight.value(S, 1.0, K, R, Q, option_type)

            # The default tolerance drops at most 1e-12 of mass on conditional
            # prices below about 100, so the two can differ by about 1e-10 in
            # price; the largest difference here is 6e-11 on the 10.84 put.
            assert price_tight == pytest.approx(price, rel=1.0e-10)


@pytest.mark.parametrize("lam", [1.0e6, 1.0e9])
def test_poisson_exposure_beyond_automatic_limit_raises(lam):
    """lambda * T of 1e6 needs about 1e6 terms and 1e9 about 1e9; both are
    past MAX_AUTO_JUMPS with the default max_jumps, so value raises at once
    instead of looping. Master returned nan for these after 201 terms."""

    model = MertonJumpDiffusion(SIGMA, lam, MU_J, DELTA_J)

    with pytest.raises(FinError, match="set max_jumps"):
        model.value(S, 1.0, K, R, Q, OptionTypes.EUROPEAN_CALL)
