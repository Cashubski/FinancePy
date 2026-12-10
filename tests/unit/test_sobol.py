# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest
from scipy.stats import qmc

from financepy.models.sobol import get_uniform_sobol, get_gaussian_sobol
from financepy.utils.error import FinError

########################################################################################


def test_fin_sobol():

    num_points = 1000
    dimensions = 3

    points = get_uniform_sobol(num_points, dimensions)

    for d in range(dimensions):
        av = 0.0
        var = 0.0

        for point in points[:, d]:
            av += point
            var += point**2

        av /= num_points
        var /= num_points

        av_error = abs(av - (1 / 2))
        var_error = abs(var - (1 / 3))
        assert av_error < 0.002
        assert var_error < 0.002


########################################################################################


def test_sobol_max_dimension_1001():
    """The direction-number tables have 1000 rows, so with the analytic first
    dimension the generator supports dimensions 1 to 1001. The last supported
    dimension must still be generated and agree with scipy's unscrambled Sobol
    sequence. All values are dyadic rationals, so comparisons are exact. This
    test also passes on master; it pins the upper limit of the new check."""

    num_points = 8
    points = get_uniform_sobol(num_points, 1001)
    assert points.shape == (num_points, 1001)

    # First and last columns as generated before the dimension check was added
    assert points[:, 0].tolist() == [0.5, 0.75, 0.25, 0.375, 0.875, 0.625, 0.125, 0.1875]
    assert points[:, 1000].tolist() == [0.5, 0.25, 0.75, 0.875, 0.375, 0.625, 0.125, 0.8125]

    # scipy starts the unscrambled sequence at the origin, financepy at the next point
    ref = qmc.Sobol(d=1001, scramble=False).random(16)[1 : num_points + 1]
    assert np.array_equal(points, ref)


def test_sobol_dimension_above_tables_raises():
    """Dimension 1002 needs a row the tables do not have. On master the njit
    loop reads past the tables and the interpreter dies with a segmentation
    fault, so this test cannot be shown failing under pytest there."""

    with pytest.raises(FinError, match="between 1 and 1001"):
        get_uniform_sobol(8, 1002)

    with pytest.raises(FinError, match="between 1 and 1001"):
        get_gaussian_sobol(8, 1002)


@pytest.mark.parametrize("dimension", [0, -1])
def test_sobol_dimension_below_one_raises(dimension):
    """Dimension 0 allocates an (n, 0) array and the first-dimension loop then
    writes past it; master returns the empty array instead of raising."""

    with pytest.raises(FinError):
        get_uniform_sobol(8, dimension)
