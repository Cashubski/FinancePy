"""Smoke tests for the conjugate gradient solver in financepy.utils.solver_cg.

The module takes its Wolfe line searches from scipy, so importing it here also
checks that those imports resolve on the scipy version the package pins.
"""

import numpy as np

from financepy.utils.solver_cg import fmin_cg

# Symmetric positive definite with eigenvalues 1.27, 3 and 4.73. The inf-norm of
# A^-1 is 16/18, so a gradient below gtol = 1e-5 puts x within 9e-6 of X_STAR and
# f within 0.5 * 4.73 * 3 * (9e-6)^2 = 6e-10 of F_STAR.
A = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
B = np.array([1.0, 2.0, 3.0])
X_STAR = np.array([2.0, 1.0, 13.0]) / 9.0
F_STAR = -43.0 / 18.0


def quadratic(x, a, b):
    return 0.5 * x @ a @ x - b @ x


def quadratic_grad(x, a, b):
    return a @ x - b


def rosenbrock(x):
    return (1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2


def rosenbrock_grad(x):
    return np.array(
        [
            -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] ** 2),
            200.0 * (x[1] - x[0] ** 2),
        ]
    )


def test_fmin_cg_quadratic_with_gradient():
    x = fmin_cg(quadratic, np.zeros(3), fprime=quadratic_grad, fargs=(A, B), disp=0)
    assert np.max(np.abs(x - X_STAR)) < 1e-5


def test_fmin_cg_quadratic_finite_difference_gradient():
    x = fmin_cg(quadratic, np.zeros(3), fargs=(A, B), disp=0)
    assert np.max(np.abs(x - X_STAR)) < 1e-5


def test_fmin_cg_full_output():
    x, fval, _, _, status, allvecs = fmin_cg(
        quadratic,
        np.zeros(3),
        fprime=quadratic_grad,
        fargs=(A, B),
        disp=0,
        full_output=1,
        retall=1,
    )
    assert status == 0
    assert abs(fval - F_STAR) < 1e-9
    assert np.array_equal(allvecs[0], np.zeros(3))
    assert np.array_equal(allvecs[-1], x)


def test_fmin_cg_rosenbrock():
    # Reaches the line_search_wolfe2 fallback once from this start. The Hessian
    # at the minimum has inverse inf-norm about 3, so gtol = 1e-5 bounds x by 3e-5.
    x, fval, _, _, status = fmin_cg(
        rosenbrock, np.array([-1.2, 1.0]), fprime=rosenbrock_grad, disp=0, full_output=1
    )
    assert status == 0
    assert np.max(np.abs(x - 1.0)) < 1e-4
    assert fval < 1e-6
