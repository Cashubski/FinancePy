# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.models.lmm_mc import lmm_swaption_vol_approx

########################################################################################

# The swaption expires at T_a on a swap running from T_a to T_b. It covers
# forwards a..b-1, which pay at T_a+1..T_b, so with p[i] = P(0, T_i+1) the
# annuity is sum(taus[k] * p[k], k = a..b-1) and the swap rate is
# (P(0, T_a) - P(0, T_b)) / annuity with P(0, T_a) = p[a-1]. This is the swap
# that lmm_swaption_pricer and lmm_sim_swaption_vol value for the same (a, b).


def rebonato_swaption_vol(a, b, fwd0, taus, zetas, rho):
    """Rebonato's approximation written out directly from the formula (Brigo
    and Mercurio, eq. 6.67) with forward vols that are flat in time."""

    p = np.cumprod(1.0 / (1.0 + fwd0 * taus))
    p_ta = 1.0 if a == 0 else p[a - 1]
    annuity = sum(taus[k] * p[k] for k in range(a, b))
    swap_rate = (p_ta - p[b - 1]) / annuity
    wts = [taus[i] * p[i] / annuity for i in range(a, b)]
    t_a = taus[:a].sum()

    var = 0.0
    for wi, i in zip(wts, range(a, b)):
        for wj, j in zip(wts, range(a, b)):
            var += wi * wj * fwd0[i] * fwd0[j] * rho[i, j] * zetas[i] * zetas[j] * t_a

    return np.sqrt(var / t_a) / swap_rate


def sloped_market(num_fwds, beta):
    """Rising curve, falling vol term structure and exponentially decaying
    forward-forward correlation on annual periods."""

    taus = np.ones(num_fwds)
    fwd0 = 0.03 + 0.004 * np.arange(num_fwds)
    zetas = 0.30 - 0.015 * np.arange(num_fwds)
    times = np.arange(num_fwds, dtype=float)
    rho = np.exp(-beta * np.abs(times[:, None] - times[None, :]))
    return fwd0, taus, zetas, rho


########################################################################################


@pytest.mark.parametrize("tau", [1.0, 0.5])
@pytest.mark.parametrize("a, b", [(1, 2), (1, 3), (1, 6), (2, 5), (5, 10), (1, 11)])
def test_flat_curve_one_factor_gives_forward_vol(a, b, tau):
    """With a flat curve, a flat caplet vol and one factor (rho = 1) every
    swap rate is the forward rate, the weights sum to one and the swap rate
    is lognormal with the forward vol, so the approximation must return it.
    The only error is floating point rounding."""

    num_fwds = 11
    sigma = 0.20
    taus = np.full(num_fwds, tau)
    fwd0 = np.full(num_fwds, 0.05)
    zetas = np.full(num_fwds, sigma)
    rho = np.ones((num_fwds, num_fwds))

    vol = lmm_swaption_vol_approx(a, b, fwd0, taus, zetas, rho)

    assert abs(vol - sigma) < 1e-12


@pytest.mark.parametrize("a", [1, 2, 3, 5, 9])
def test_one_period_swap_gives_forward_vol(a):
    """A swap over a single period (b = a + 1) is the forward a itself, so its
    vol is zetas[a] whatever the curve, the vol term structure or the
    correlation. The old annuity sum was empty here and the function raised."""

    fwd0, taus, zetas, rho = sloped_market(11, 0.1)

    vol = lmm_swaption_vol_approx(a, a + 1, fwd0, taus, zetas, rho)

    assert abs(vol - zetas[a]) < 1e-12


@pytest.mark.parametrize("a, b", [(1, 3), (1, 6), (2, 5), (3, 8), (5, 10), (1, 11)])
def test_sloped_curve_matches_direct_formula(a, b):
    """Rising curve 3% to 7%, caplet vols falling from 28.5% to 15% and a
    decaying correlation: the library agrees with the formula written out
    directly to rounding. With rho <= 1 the swaption vol is also bounded by the
    largest caplet vol in the swap, which the old weights (summing to more than
    one) breached."""

    fwd0, taus, zetas, rho = sloped_market(11, 0.1)

    vol = lmm_swaption_vol_approx(a, b, fwd0, taus, zetas, rho)
    expected = rebonato_swaption_vol(a, b, fwd0, taus, zetas, rho)

    assert abs(vol - expected) < 1e-12
    assert vol <= zetas[a:b].max()
