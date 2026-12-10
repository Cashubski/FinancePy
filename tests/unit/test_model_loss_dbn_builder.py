# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.models.gauss_copula_onefactor import gauss_loss_dbn_hetero_adj_binomial
from financepy.models.gauss_copula_onefactor import gauss_loss_dbn_recursion_gcd
from financepy.models.indep_loss_dbn_builder import portfolio_gcd
from financepy.models.indep_loss_dbn_builder import indep_loss_dbn_recursion_gcd
from financepy.models.gauss_copula_onefactor import gauss_tranche_surv_prob_recursion
from financepy.utils.math import pair_gcd

########################################################################################


def test_fin_loss_dbn_builder():

    num_steps = 100

    num_credits = 125
    default_prob = 0.30
    loss_ratio = np.ones(num_credits)
    loss_units = np.ones(num_credits)

    beta_results = [
        (0.0, [0.0, 0.0, 0.0, 0.0]),
        (0.1, [0.0, 0.0, 0.0, 0.0]),
        (0.2, [0.0, 0.0, 0.0002, 0.0007]),
        (0.3, [0.0024, 0.0137, 0.0452, 0.112]),
        (0.4, [0.1385, 0.4565, 0.9554, 1.6197]),
        (0.5, [1.8407, 3.7058, 5.438, 7.0129]),
        (0.6, [10.8867, 13.7192, 15.1243, 15.9465]),
        (0.7, [40.0004, 31.1565, 27.1576, 24.6269]),
        (0.8, [109.9206, 49.5193, 35.5341, 28.7603]),
    ]

    for beta, results in beta_results:

        default_probs = np.ones(num_credits) * default_prob
        beta_vector = np.ones(num_credits) * beta

        dbn1 = gauss_loss_dbn_recursion_gcd(
            num_credits, default_probs, loss_units, beta_vector, num_steps
        )
        assert [round(x * 1000, 4) for x in dbn1[:4]] == results

        dbn2 = gauss_loss_dbn_hetero_adj_binomial(
            num_credits, default_probs, loss_ratio, beta_vector, num_steps
        )
        assert [round(x * 1000, 4) for x in dbn2[:4]] == results


def test_pair_gcd_uses_integer_remainders_and_handles_zero():
    assert pair_gcd(12.0, 8.0) == 4.0
    assert pair_gcd(0.0, 8.0) == 8.0
    assert pair_gcd(8.0, 0.0) == 8.0
    assert pair_gcd(0.0, 0.0) == 0.0
    assert pair_gcd(-12.0, 8.0) == 4.0


@pytest.mark.parametrize(
    "losses, expected",
    [
        ([0.12, 0.08], 0.04),
        ([0.0, 0.2, 0.3], 0.1),
        # (1 - 0.3) / 100 scaled by 1e6 is 6999.999999999999 in floating point
        ([(1.0 - 0.4) / 100, (1.0 - 0.3) / 100], 0.001),
    ],
)
def test_portfolio_gcd_preserves_heterogeneous_loss_units(losses, expected):
    assert portfolio_gcd(np.array(losses)) == pytest.approx(expected)


def test_recursion_builders_round_loss_units_to_integers():

    # 0.0048 / 0.0008 is 5.999999999999999 in floating point, which is how a
    # 40% recovery name on a 40%/30% lattice used to reach the builders
    loss_units = np.array([0.0048 / 0.0008, 0.0056 / 0.0008])
    assert loss_units[0] != 6.0
    default_probs = np.array([0.3, 0.4])

    dbn = indep_loss_dbn_recursion_gcd(2, default_probs, loss_units)
    assert len(dbn) == 14
    assert dbn[13] == pytest.approx(0.3 * 0.4)
    assert dbn.sum() == pytest.approx(1.0, abs=1e-14)

    beta_vector = np.array([0.5, 0.5])
    dbn = gauss_loss_dbn_recursion_gcd(2, default_probs, loss_units, beta_vector, 200)
    assert len(dbn) == 14
    # the integration over [-7, 7] misses 2 N(-7), about 2.6e-12, of the mass
    assert dbn.sum() == pytest.approx(1.0, abs=1e-10)


def test_tranche_survival_handles_zero_loss_credits():
    result = gauss_tranche_surv_prob_recursion(
        0.0,
        0.25,
        2,
        np.array([0.9, 0.9]),
        np.array([1.0, 0.5]),
        np.array([0.0, 0.0]),
        100,
    )

    assert result == pytest.approx(0.9, abs=1e-3)


def test_tranche_survival_is_one_when_all_recoveries_are_full():
    result = gauss_tranche_surv_prob_recursion(
        0.0,
        0.25,
        2,
        np.array([0.9, 0.9]),
        np.array([1.0, 1.0]),
        np.array([0.0, 0.0]),
        100,
    )

    assert result == 1.0
