"""The Nelder-Mead shrink step must leave the vertex ordering a valid permutation."""

import numpy as np
import pytest
from numba import njit
from scipy.optimize import minimize

from financepy.utils.solver_nm import nelder_mead

TOL = 1e-10
MAX_ITER = 1000


@njit
def mccormick(x):
    """McCormick function. Minimum at (1/2 - pi/3, -1/2 - pi/3) with value -sqrt(3)/2 - pi/3."""
    return np.sin(x[0] + x[1]) + (x[0] - x[1]) ** 2 - 1.5 * x[0] + 2.5 * x[1] + 1.0


@njit
def two_basin(x, a, c):
    """A deep Gaussian well at c with shape matrix a and a shallow one at -c."""
    d = x - c
    e = x + c
    return -np.exp(-d @ a @ d) - 0.3 * np.exp(-e @ e)


@njit
def quadratic_linear(x):
    """Sum of i^2 x_i^2 + x_i. Minimum at x_i = -1 / (2 i^2) with value -sum(1 / (4 i^2))."""
    s = 0.0
    for i in range(x.size):
        s += (i + 1.0) ** 2 * x[i] * x[i] + x[i]
    return s


def _scipy_nelder_mead(fun, x0, args=()):
    opt = minimize(
        lambda x: fun(x, *args), x0, method="Nelder-Mead",
        options={"xatol": TOL, "fatol": TOL, "maxiter": 5 * MAX_ITER},
    )
    assert opt.success
    return opt


def test_mccormick_from_origin_converges_after_shrink_steps():
    """From the origin a shrink occurs with the best vertex at index 2. The old re-sort then
    duplicated that index and dropped another, so the loop ran to max_iter without success."""
    result = nelder_mead(mccormick, np.array([0.0, 0.0]), tol_f=TOL, tol_x=TOL, max_iter=MAX_ITER)

    x_star = np.array([0.5 - np.pi / 3.0, -0.5 - np.pi / 3.0])
    f_star = -np.sqrt(3.0) / 2.0 - np.pi / 3.0

    assert result.success
    assert result.nit < MAX_ITER // 2  # 114 here, the same as scipy to within one iteration
    assert result.fun == pytest.approx(f_star, abs=1e-10)
    np.testing.assert_allclose(result.x, x_star, atol=1e-6)
    assert np.max(np.abs(result.final_simplex - result.x)) < TOL


def test_two_basin_finds_the_deeper_well_like_scipy():
    """With a vertex lost from the ordering the simplex was confined to a line and stopped in
    the shallow well (f = -0.247). The full re-sort reaches the deep well, as scipy does."""
    a = np.array([[3.0, 0.1], [0.1, 6.3]])
    c = np.array([-0.59, 0.59])
    x0 = np.array([-3.16, 2.95])

    result = nelder_mead(two_basin, x0.copy(), args=(a, c), tol_f=TOL, tol_x=TOL, max_iter=MAX_ITER)
    reference = _scipy_nelder_mead(two_basin, x0, args=(a, c))

    assert result.success
    assert result.nit < MAX_ITER // 2  # 84 here against 86 for scipy
    assert result.fun < -1.0
    assert result.fun == pytest.approx(reference.fun, abs=1e-9)
    np.testing.assert_allclose(result.x, reference.x, atol=1e-6)
    # the returned point is the best vertex of the final simplex
    assert result.fun <= min(two_basin(v, a, c) for v in result.final_simplex)


@pytest.mark.parametrize(
    "x0",
    [
        np.array([3.0, -2.0, 1.0]),
        np.array([3.0, -2.0, 1.0, 0.5]),
        np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
    ],
)
def test_quadratic_in_three_to_five_dimensions_matches_analytic_minimum(x0):
    """Shrinks with the best vertex away from index 0 occur in every dimension."""
    n = x0.size
    i = np.arange(1, n + 1, dtype=np.float64)
    x_star = -0.5 / i**2
    f_star = -np.sum(0.25 / i**2)

    result = nelder_mead(quadratic_linear, x0, tol_f=TOL, tol_x=TOL, max_iter=MAX_ITER)

    assert result.success
    assert result.nit < MAX_ITER // 2  # 140, 237 and 357 here
    assert result.fun == pytest.approx(f_star, abs=1e-10)
    np.testing.assert_allclose(result.x, x_star, atol=1e-6)
