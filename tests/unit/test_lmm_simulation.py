# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.models.lmm_mc import lmm_cap_flr_pricer
from financepy.models.lmm_mc import lmm_simulate_fwds_1f
from financepy.models.lmm_mc import lmm_simulate_fwds_mf
from financepy.models.sobol import get_uniform_sobol
from financepy.utils.error import FinError
from financepy.utils.math import normcdf
from financepy.utils.math import norminvcdf

########################################################################################

# Annual grid of 11 forwards on a flat 5% curve with a flat 25% caplet vol, as
# in the Hull examples. An error in the drift grows with maturity and vol, so
# this is where it shows. Sobol paths are deterministic, so the errors quoted
# in the tests below are reproducible and the seed only matters for the
# pseudo-random branch.

NUM_FWDS = 11
TAUS = np.ones(NUM_FWDS)
FWD0 = np.full(NUM_FWDS, 0.05)
VOL = 0.25
GAMMAS = np.array([0.0] + [VOL] * (NUM_FWDS - 1))  # the forward fixing today has no vol
NUM_PATHS = 100000
USE_SOBOL = 1
SEED = 42
BP = 1e-4

# Semi-annual grid of 8 forwards on a flat 4% curve with a flat 20% vol for the
# cap and floor strip.

CAP_NUM_FWDS = 8
CAP_TAUS = np.full(CAP_NUM_FWDS, 0.5)
CAP_FWD0 = np.full(CAP_NUM_FWDS, 0.04)
CAP_VOL = 0.20
CAP_GAMMAS = np.array([0.0] + [CAP_VOL] * (CAP_NUM_FWDS - 1))
CAP_NUM_PATHS = 50000


def deflated_bond_errors(fwds, fwd0, taus, j):
    """In the spot measure the deflated bond prices P(T_j, T_k+1) / B(T_j) are
    martingales, so their path average must equal P(0, T_k+1). Returns the
    discrepancies for k = j..num_fwds-1."""

    p0 = np.cumprod(1.0 / (1.0 + fwd0 * taus))

    bank = np.ones(fwds.shape[0])
    for m in range(j):
        bank *= 1.0 + taus[m] * fwds[:, m, m]

    p_j = np.ones(fwds.shape[0])
    errors = []
    for k in range(j, len(fwd0)):
        p_j = p_j / (1.0 + taus[k] * fwds[:, j, k])
        errors.append(np.mean(p_j / bank) - p0[k])

    return np.array(errors)


def predictor_corrector_step(fwd_j, j, gammas, taus, w):
    """One time step of the one-factor spot measure LMM, Hull OFOD eq. 32.14
    with a predictor-corrector drift: the drift is evaluated on the current
    forwards, the forwards are advanced, and the step is repeated with the
    drift averaged between the current and the predicted forwards, each
    forward entering the drift sum with its own predicted value."""

    dt = taus[j]
    predicted = fwd_j.copy()
    fwd_next = fwd_j.copy()

    for k in range(j, len(fwd_j)):
        z_k = gammas[k - j]

        def drift(f):
            return sum(
                z_k * f[i] * taus[i] * gammas[i - j] / (1.0 + f[i] * taus[i])
                for i in range(j + 1, k + 1)
            )

        diffusion = -0.5 * z_k**2 * dt + z_k * w * np.sqrt(dt)
        predicted[k] = fwd_j[k] * np.exp(drift(fwd_j) * dt + diffusion)
        mu = 0.5 * (drift(fwd_j) + drift(predicted))
        fwd_next[k] = fwd_j[k] * np.exp(mu * dt + diffusion)

    return fwd_next


def black_caplet(fwd, strike, vol, t_exp, tau, df, is_cap):
    """Black (1976) caplet or floorlet on a forward fixing at t_exp and paying
    tau times the rate at the end of the period; discounted intrinsic value
    when the fixing is today."""

    if t_exp == 0.0:
        intrinsic = max(fwd - strike, 0.0) if is_cap else max(strike - fwd, 0.0)
        return intrinsic * tau * df

    sd = vol * np.sqrt(t_exp)
    d1 = (np.log(fwd / strike) + 0.5 * sd**2) / sd
    d2 = d1 - sd

    if is_cap:
        return (fwd * normcdf(d1) - strike * normcdf(d2)) * tau * df

    return (strike * normcdf(-d2) - fwd * normcdf(-d1)) * tau * df


########################################################################################


def test_one_factor_deflated_bond_prices_are_martingales():
    """Largest martingale error over every fixing date and bond with 100,000
    Sobol paths is 0.17 bp of notional. With the corrector drift evaluated at
    the wrong forward it is 1.97 bp, at the 9 year fixing of the longest bond."""

    fwds = lmm_simulate_fwds_1f(NUM_FWDS, NUM_PATHS, 0, FWD0, GAMMAS, TAUS, USE_SOBOL, SEED)

    worst = max(np.abs(deflated_bond_errors(fwds, FWD0, TAUS, j)).max() for j in range(1, NUM_FWDS))

    assert worst < 0.5 * BP


def test_multi_factor_deflated_bond_prices_are_martingales():
    """Two factors, a flat 20% level factor and a 30% wide tilt. Largest
    martingale error with 100,000 Sobol paths is 0.10 bp of notional, against
    1.29 bp with the wrong forward in the corrector drift."""

    lambdas = np.zeros((2, NUM_FWDS))
    lambdas[0, 1:] = 0.20
    lambdas[1, 1:] = np.linspace(-0.15, 0.15, NUM_FWDS - 1)

    fwds = lmm_simulate_fwds_mf(NUM_FWDS, 2, NUM_PATHS, 0, FWD0, lambdas, TAUS, USE_SOBOL, SEED)

    worst = max(np.abs(deflated_bond_errors(fwds, FWD0, TAUS, j)).max() for j in range(1, NUM_FWDS))

    assert worst < 0.5 * BP


def test_one_factor_steps_match_predictor_corrector_scheme():
    """Two antithetic pairs on an uneven grid, every time step checked against
    the scheme written out above with the same Sobol draws the library uses.
    Independent of Monte Carlo noise: the forwards agree to 1e-17 and differ
    by up to 4e-5 when the corrector drift reads the wrong forward."""

    num_fwds = 5
    taus = np.array([0.5, 0.5, 1.0, 1.0, 0.5])
    fwd0 = np.array([0.03, 0.035, 0.04, 0.045, 0.05])
    gammas = np.array([0.0, 0.30, 0.25, 0.20, 0.15])
    num_paths = 4
    half = num_paths // 2

    fwds = lmm_simulate_fwds_1f(num_fwds, num_paths, 0, fwd0, gammas, taus, USE_SOBOL, SEED)

    rands = get_uniform_sobol(half, num_fwds)

    for i_path in range(num_paths):
        sign = 1.0 if i_path < half else -1.0
        draws = [sign * norminvcdf(u) for u in rands[i_path % half]]

        fwd_j = fwd0.copy()
        for j in range(num_fwds - 1):
            fwd_j = predictor_corrector_step(fwd_j, j, gammas, taus, draws[j])
            # forwards that fixed before T_j are not carried by the library
            assert np.allclose(fwds[i_path, j + 1, j:], fwd_j[j:], rtol=0.0, atol=1e-14)


def test_multi_factor_with_one_factor_matches_one_factor_simulation():
    """The two simulations take the same Sobol draws, so with one factor the
    multi-factor paths must reproduce the one-factor paths."""

    num_paths = 20000
    fwds_1f = lmm_simulate_fwds_1f(NUM_FWDS, num_paths, 0, FWD0, GAMMAS, TAUS, USE_SOBOL, SEED)
    lambdas = GAMMAS.reshape(1, NUM_FWDS)
    fwds_mf = lmm_simulate_fwds_mf(NUM_FWDS, 1, num_paths, 0, FWD0, lambdas, TAUS, USE_SOBOL, SEED)

    for j in range(NUM_FWDS):
        assert np.allclose(fwds_mf[:, j, j:], fwds_1f[:, j, j:], rtol=0.0, atol=1e-13)


########################################################################################


@pytest.fixture(scope="module")
def semi_annual_paths():
    return lmm_simulate_fwds_1f(
        CAP_NUM_FWDS, CAP_NUM_PATHS, 0, CAP_FWD0, CAP_GAMMAS, CAP_TAUS, USE_SOBOL, SEED
    )


@pytest.mark.parametrize("is_cap", [1, 0])
@pytest.mark.parametrize("strike", [0.035, 0.045])
def test_cap_flr_pricer_matches_black(semi_annual_paths, strike, is_cap):
    """One value per forward, the first being the discounted intrinsic value of
    the caplet that fixes today, each within 0.1 bp of notional of Black. The
    largest error with 50,000 Sobol paths is 0.03 bp; the iid standard error of
    the longest caplet is 0.10 to 0.23 bp across the four cases."""

    values = lmm_cap_flr_pricer(
        CAP_NUM_FWDS, CAP_NUM_PATHS, strike, CAP_FWD0, semi_annual_paths, CAP_TAUS, is_cap
    )

    assert len(values) == CAP_NUM_FWDS

    dfs = np.cumprod(1.0 / (1.0 + CAP_FWD0 * CAP_TAUS))
    t_exp = np.concatenate(([0.0], np.cumsum(CAP_TAUS)[:-1]))
    black = np.array(
        [
            black_caplet(CAP_FWD0[j], strike, CAP_VOL, t_exp[j], CAP_TAUS[j], dfs[j], is_cap)
            for j in range(CAP_NUM_FWDS)
        ]
    )

    assert np.abs(values - black).max() < 0.1 * BP


def test_cap_flr_pricer_discounts_with_spot_measure_numeraire(semi_annual_paths):
    """The pricer must average payoff / B(T_j+1) over the paths, with B the
    bank account rolled up at the realised fixings. This checks the numeraire
    indexing exactly, free of Monte Carlo noise."""

    strike = 0.045
    fixings = np.array([semi_annual_paths[:, j, j] for j in range(CAP_NUM_FWDS)])
    bank = np.cumprod(1.0 + CAP_TAUS[:, None] * fixings, axis=0)

    cap = lmm_cap_flr_pricer(
        CAP_NUM_FWDS, CAP_NUM_PATHS, strike, CAP_FWD0, semi_annual_paths, CAP_TAUS, 1
    )
    flr = lmm_cap_flr_pricer(
        CAP_NUM_FWDS, CAP_NUM_PATHS, strike, CAP_FWD0, semi_annual_paths, CAP_TAUS, 0
    )

    expected_cap = np.mean(np.maximum(fixings - strike, 0.0) * CAP_TAUS[:, None] / bank, axis=1)
    expected_flr = np.mean(np.maximum(strike - fixings, 0.0) * CAP_TAUS[:, None] / bank, axis=1)

    assert np.allclose(cap, expected_cap, rtol=0.0, atol=1e-12)
    assert np.allclose(flr, expected_flr, rtol=0.0, atol=1e-12)


def test_cap_floor_parity(semi_annual_paths):
    """Caplet less floorlet at the same strike is a forward on the fixing, worth
    (F - K) tau P(0, T_j+1). Largest deviation with these paths is 0.03 bp."""

    strike = 0.045
    dfs = np.cumprod(1.0 / (1.0 + CAP_FWD0 * CAP_TAUS))

    cap = lmm_cap_flr_pricer(
        CAP_NUM_FWDS, CAP_NUM_PATHS, strike, CAP_FWD0, semi_annual_paths, CAP_TAUS, 1
    )
    flr = lmm_cap_flr_pricer(
        CAP_NUM_FWDS, CAP_NUM_PATHS, strike, CAP_FWD0, semi_annual_paths, CAP_TAUS, 0
    )

    forward = (CAP_FWD0 - strike) * CAP_TAUS * dfs

    assert np.abs(cap - flr - forward).max() < 0.1 * BP


def test_cap_flr_pricer_rejects_unknown_cap_floor_flag(semi_annual_paths):

    with pytest.raises(FinError):
        lmm_cap_flr_pricer(
            CAP_NUM_FWDS, CAP_NUM_PATHS, 0.045, CAP_FWD0, semi_annual_paths, CAP_TAUS, 2
        )
