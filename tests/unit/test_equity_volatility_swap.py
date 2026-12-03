# Copyright (C) 2018-2026 Dominic O'Kane

from decimal import Decimal, localcontext
import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.volatility.equity_vol_curve import EquityVolCurve
from financepy.products.equity.equity_variance_swap import EquityVarianceSwap
from financepy.products.equity.equity_volatility_swap import EquityVolatilitySwap
from financepy.utils.date import Date
from financepy.utils.error import FinError
from financepy.utils.global_vars import G_DAYS_IN_YEAR


def _vol_skew(k, atm_vol, atm_k, skew):
    return atm_vol + skew * (k - atm_k)


def test_fair_strike_zero_vol_of_vol_matches_sqrt_variance():
    """With vol_of_vol=0, fair volatility strike equals sqrt(fair variance strike)."""
    start_dt = Date(20, 3, 2018)
    value_dt = Date(20, 3, 2018)
    tenor = "3M"
    s = 100.0
    r = 0.05
    q = 0.01
    t = 0.25

    discount_curve = FlatDiscountCurve(value_dt, r)
    dividend_curve = FlatDiscountCurve(value_dt, q)

    strikes = np.linspace(50.0, 160.0, 23)
    vols = _vol_skew(strikes, 0.20, 100.0, -0.0015)
    vol_curve = EquityVolCurve(strikes, vols, s, t, r, q)

    var_swap = EquityVarianceSwap(start_dt, tenor, 0.04)
    vol_swap = EquityVolatilitySwap(start_dt, tenor, 0.20)

    k_var = var_swap.fair_strike(
        value_dt, s, dividend_curve, vol_curve, 12, 12, 5.0, discount_curve, True
    )
    k_vol = vol_swap.fair_strike(
        value_dt, s, dividend_curve, vol_curve, 12, 12, 5.0, discount_curve, True, vol_of_vol=0.0
    )

    assert k_vol == pytest.approx(np.sqrt(k_var), rel=1e-12)
    assert vol_swap.num_put_options == var_swap.num_put_options
    assert vol_swap.num_call_options == var_swap.num_call_options

    k_var_approx = var_swap.fair_strike_approx(value_dt, s, strikes, vols)
    k_vol_approx = vol_swap.fair_strike_approx(value_dt, s, strikes, vols, vol_of_vol=0.0)
    assert k_vol_approx == pytest.approx(np.sqrt(k_var_approx), rel=1e-12)


def test_fair_strike_flat_vol_limit():
    """Under flat volatility and zero vol-of-vol, fair strike approaches sigma."""
    value_dt = Date(1, 1, 2026)
    maturity_dt = Date(1, 1, 2027)
    t_exp = (maturity_dt - value_dt) / G_DAYS_IN_YEAR
    r, q, sigma, stock_price = 0.05, 0.02, 0.25, 100.0

    discount_curve = FlatDiscountCurve(value_dt, r)
    dividend_curve = FlatDiscountCurve(value_dt, q)
    strikes = np.linspace(20.0, 300.0, 281)
    vol_curve = EquityVolCurve(
        strikes, np.full(len(strikes), sigma), stock_price, t_exp, r, q
    )

    vol_swap = EquityVolatilitySwap(value_dt, maturity_dt, sigma)
    fair_vol = vol_swap.fair_strike(
        value_dt, stock_price, dividend_curve, vol_curve, 120, 120, 1.0, discount_curve
    )
    assert abs(fair_vol - sigma) / sigma < 0.01


def test_convexity_adjustment_reduces_fair_strike():
    """By Jensen's inequality, positive vol-of-vol strictly lowers fair vol strike."""
    start_dt = Date(1, 1, 2026)
    maturity_dt = Date(1, 1, 2027)
    t_mat = (maturity_dt - start_dt) / G_DAYS_IN_YEAR
    fair_var = 0.04

    k_vol_0 = EquityVolatilitySwap.fair_strike_from_variance(fair_var, t_mat, vol_of_vol=0.0)
    k_vol_1 = EquityVolatilitySwap.fair_strike_from_variance(fair_var, t_mat, vol_of_vol=0.3)
    k_vol_2 = EquityVolatilitySwap.fair_strike_from_variance(fair_var, t_mat, vol_of_vol=0.6)

    assert k_vol_0 == pytest.approx(0.20, rel=1e-12)
    assert k_vol_2 < k_vol_1 < k_vol_0
    expected_k1 = 0.20 * (1.0 - (1.0 / 6.0) * (0.3**2) * t_mat)
    assert k_vol_1 == pytest.approx(expected_k1, rel=1e-12)


def test_convexity_adjustment_against_monte_carlo_lognormal_vol():
    """Verify the analytical convexity adjustment against Monte Carlo simulation
    of lognormal instantaneous volatility d(sigma)/sigma = nu dW."""
    rng = np.random.default_rng(42)
    sigma0 = 0.25
    nu = 0.40
    t_mat = 1.0
    num_steps = 252
    num_paths = 40_000
    dt = t_mat / num_steps

    z = rng.standard_normal((num_paths, num_steps))
    log_sigma = np.zeros((num_paths, num_steps + 1))
    log_sigma[:, 0] = np.log(sigma0)
    drift = -0.5 * (nu**2) * dt
    vol_step = nu * np.sqrt(dt)
    log_sigma[:, 1:] = log_sigma[:, [0]] + np.cumsum(drift + vol_step * z, axis=1)

    sigma_paths = np.exp(log_sigma)
    # Integrated variance over [0, T] using trapezoidal rule on sigma_t^2
    v_bar = np.trapezoid(sigma_paths**2, dx=dt, axis=1) / t_mat
    mc_fair_var = float(np.mean(v_bar))
    mc_fair_vol = float(np.mean(np.sqrt(v_bar)))

    analytic_fair_vol = EquityVolatilitySwap.fair_strike_from_variance(
        mc_fair_var, t_mat, vol_of_vol=nu
    )
    # Second-order Taylor matches MC E[sqrt(V_bar)] within ~5 bps
    assert mc_fair_vol < np.sqrt(mc_fair_var)
    assert abs(analytic_fair_vol - mc_fair_vol) < 5e-4


@pytest.mark.parametrize("pay_strike", [None, True, False], ids=["default", "pay", "receive"])
@pytest.mark.parametrize(
    "elapsed, realised, remaining",
    [
        (0, "0.25", "0.18"),
        (91, "0.30", "0.15"),
        (200, "0.12", "0.22"),
        (365, "0.24", "0.18"),
        (365, "0.20", "0.18"),
    ],
    ids=["inception", "mid_above", "mid_below", "maturity", "par"],
)
def test_volatility_swap_direction_and_valuation(pay_strike, elapsed, realised, remaining):
    """Receiving the strike reverses the discounted net payoff, and mid-life
    expected volatility aggregates in variance space."""
    start = Date(1, 1, 2025)
    maturity = Date(1, 1, 2026)
    value_dt = start.add_days(elapsed)
    curve = FlatDiscountCurve(value_dt, 0.031)
    kwargs = {} if pay_strike is None else {"pay_strike_flag": pay_strike}
    swap = EquityVolatilitySwap(start, maturity, 0.20, notional=1_000_000.0, **kwargs)

    with localcontext() as ctx:
        ctx.prec = 60
        total = Decimal(365)
        elapsed_d = Decimal(elapsed)
        left = total - elapsed_d
        df = (-Decimal("0.031") * left / total).exp()
        expected_var = (
            elapsed_d * (Decimal(realised) ** 2) + left * (Decimal(remaining) ** 2)
        ) / total
        expected_vol = expected_var.sqrt()
        signed = -1 if pay_strike is False else 1
        expected = signed * df * Decimal(1_000_000) * (expected_vol - Decimal("0.20"))

    actual = swap.value(value_dt, float(realised), float(remaining), curve)
    assert actual == pytest.approx(float(expected), rel=1e-12, abs=1e-10)


def test_realised_volatility_constant_returns():
    """Constant daily log returns r give annualised realised vol sqrt(252) * |r|."""
    start = Date(1, 1, 2025)
    swap = EquityVolatilitySwap(start, "3M", 0.20)
    daily_r = 0.01
    prices = 100.0 * np.exp(daily_r * np.arange(21))
    assert swap.realised_volatility(prices, use_logs=True) == pytest.approx(
        np.sqrt(252.0) * daily_r, rel=1e-12
    )


def test_validation_errors():
    """Invalid inputs raise FinError."""
    start = Date(1, 1, 2025)
    maturity = Date(1, 1, 2026)
    curve = FlatDiscountCurve(start, 0.03)

    with pytest.raises(FinError):
        EquityVolatilitySwap(start, maturity, -0.1)

    with pytest.raises(FinError):
        EquityVolatilitySwap(maturity, start, 0.2)

    swap = EquityVolatilitySwap(start, maturity, 0.20)
    with pytest.raises(FinError):
        swap.value(start.add_days(-1), 0.2, 0.2, curve)

    with pytest.raises(FinError):
        swap.value(start, -0.1, 0.2, curve)

    with pytest.raises(FinError):
        EquityVolatilitySwap.fair_strike_from_variance(0.04, 1.0, vol_of_vol=-0.1)

    with pytest.raises(FinError):
        EquityVolatilitySwap.fair_strike_from_variance(0.04, 1.0, vol_of_vol=3.0)
