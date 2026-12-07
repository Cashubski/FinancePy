"""Independent Gaussian-integral, semigroup, and one-factor checks for G2++."""

from math import erf, exp, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from financepy.models.g2pp import G2PlusPlus
from financepy.utils.error import FinError


class Curve:
    def df_t(self, t):
        return exp(-0.025 * t - 0.0002 * t * t)


curve = Curve()


def _integrated_variance(model, h):
    # Integrate the variance of the short-rate integral, not the mixed
    # factor/short-rate covariances used by zcb. Handles Brownian limits.
    def b(k, t):
        return -np.expm1(-k * t) / k if k else t

    def integrand(t):
        x, y = model.sigma * b(model.a, t), model.eta * b(model.b, t)
        return (x - y)**2 + 2 * (1 + model.rho) * x * y

    return quad(integrand, 0, h, epsabs=1e-15)[0]


@pytest.mark.parametrize("a,b,rho", [
    (0.4, 0.015, -0.65), (0., 0.25, 0.8), (0.2, 0., -1.), (0., 0., 1.),
    (1e-13, 1e-14, 0.25), (0.1, 0.5, 1.), (20., 0.1, -0.5),
])
def test_bond_against_integrated_variance(a, b, rho):
    m = G2PlusPlus(a, 0.015, b, 0.022, rho)
    t, maturity, x, y = 2.4, 8.1, 0.021, -0.007
    dt = maturity - t
    bx = quad(lambda u: exp(-a * u), 0, dt)[0]
    by = quad(lambda u: exp(-b * u), 0, dt)[0]
    correction = (_integrated_variance(m, dt) + _integrated_variance(m, t)
                  - _integrated_variance(m, maturity)) / 2
    expected = curve.df_t(maturity) / curve.df_t(t) * exp(correction - bx*x - by*y)
    assert_allclose(m.zcb(t, maturity, x, y, curve), expected, rtol=2e-14)
    assert m.zcb(0, maturity, 0., 0., curve) == curve.df_t(maturity)
    assert m.zcb(t, t, x, y, curve) == 1.0


@pytest.mark.parametrize("rho", [-1., -0.35, 1.])
def test_ou_semigroup(rho):
    a, b, u, v = 0.1, 0.6, 0.7, 3.3
    m = G2PlusPlus(a, 0.018, b, 0.016, rho)
    mean, cov = m.transition_moments(u, 0.021, -0.014)
    mean2, cov2 = m.transition_moments(v, *mean)
    decay = np.diag(np.exp(-np.array([a, b]) * v))
    full_mean, full_cov = m.transition_moments(u + v, 0.021, -0.014)
    assert_allclose(full_mean, mean2)
    assert_allclose(full_cov, decay @ cov @ decay + cov2)
    assert np.min(np.linalg.eigvalsh(full_cov)) >= 0


@pytest.mark.parametrize("a,b,s,e,rho", [
    (0.26, 0.011, 0.035, 0.018, -0.65), (0., 0.4, 0.01, 0.02, 1.),
    (0., 0., 0.02, 0.02, -1.), (0.2, 0.200002, 0.02, 0.02, -1.),
    (0.2, 0.1, 0.0, 0.05, 0), (0.1, 0.2, 0., 0., 0.3),
])
def test_atm_option_direct_volatility(a, b, s, e, rho):
    t, maturity = 2., 8.
    m = G2PlusPlus(a, s, b, e, rho)
    bx, by = [quad(lambda u: exp(-k * u), 0, maturity - t)[0] for k in (a, b)]
    def instantaneous(u):
        f, g = s * bx * exp(-a * u), e * by * exp(-b * u)
        return (f - g)**2 + 2 * (1 + rho) * f * g

    variance = quad(instantaneous, 0, t, epsabs=1e-26)[0]
    strike = curve.df_t(maturity) / curve.df_t(t)
    expected = curve.df_t(maturity) * erf(sqrt(variance / 8))
    assert_allclose(m.option_on_zcb(t, maturity, strike, 1., curve),
                    (expected, expected), rtol=3e-10, atol=4e-17)


def test_put_call_parity_and_boundaries():
    m = G2PlusPlus(0.03, 0.02, 0.12, 0.04, 0.6)
    mat = 7.
    for t, k in [(0., 90.), (mat, 110.), (0.5, 80.), (0.5, 0.), (4., 110.)]:
        c, p = m.option_on_zcb(t, mat, k, 100., curve)
        assert min(c, p) >= 0
        assert_allclose(c - p, 100 * curve.df_t(mat) - k * curve.df_t(t), atol=1e-13)
        if not t or t == mat or not k:
            assert min(c, p) == 0.


def test_equal_factors_cancel_pathwise():
    m = G2PlusPlus(0.1, 0.012, 0.1, 0.012, -1.)
    p = curve.df_t(5.) / curve.df_t(1.)
    assert m.zcb(1., 5., 0.01, -0.01, curve) == p
    assert m.option_on_zcb(1., 5., p, 1., curve) == (0., 0.)


def test_invalid_arguments():
    with pytest.raises(FinError):
        G2PlusPlus(0.1, 0.02, 0.1, 0.01, 1.1)
    m = G2PlusPlus(0.1, 0.02, 0.1, 0.01, -1)
    with pytest.raises(FinError):
        m.option_on_zcb(6., 1., 1., 1., curve)
    with pytest.raises(FinError):
        m.transition_moments(-0.1)


def test_financepy_curve_against_quantlib_reference():
    # Fixed QuantLib 1.44 reference values, with continuous compounding and
    # unit bond face: no external pricing dependency is needed for this test.
    from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
    from financepy.utils.date import Date
    from financepy.utils.frequency import FrequencyTypes

    flat = FlatDiscountCurve(Date(3, 2, 2026), 0.027, FrequencyTypes.CONTINUOUS)
    model = G2PlusPlus(0.025, 0.013, 0.06, 0.024, -0.8)
    assert_allclose(model.zcb(3., 10., 0.018, -0.007, flat), 0.7568112317161527,
                    rtol=3e-14)
    assert_allclose(model.option_on_zcb(3., 10., 0.84, 1., flat),
                    [0.03608680336108683, 0.04735000983770421], atol=2e-14)
