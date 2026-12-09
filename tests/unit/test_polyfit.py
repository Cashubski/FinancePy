import numpy as np

from financepy.utils.polyfit import fit_poly, eval_polynomial


def test_fit_and_eval_poly():

    x = np.array([0.0, 1.0, 2.0, 3.0])
    p = fit_poly(x, 1.0 + 2.0 * x + 3.0 * x**2, 2)
    assert np.allclose(p, [3.0, 2.0, 1.0])
    assert np.allclose(eval_polynomial(p, np.array([4.0])), [57.0])
