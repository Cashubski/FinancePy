# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

from fractions import Fraction
from math import gcd

import numpy as np
import pytest
from scipy.stats import norm

from financepy.utils.date import Date
from financepy.models.gauss_copula_onefactor import gauss_tranche_surv_prob_recursion
from financepy.models.gauss_copula_onefactor import gauss_tranche_surv_prob_adj_binomial
from financepy.products.credit.cds import CDS
from financepy.products.credit.cds_tranche import CDSTranche
from financepy.products.credit.cds_tranche import DefaultLossDbnAlgoTypes
from financepy.market.curves.cds_curve import CDSCurve

from .helpers import build_ibor_curve

########################################################################################

# Portfolios with two recovery rates whose loss amounts (1 - R) / n are not multiples
# of each other, so the loss lattice has several gcd units per name. On 125 names
# (0.40, 0.30) gives units of 6 and 7 and (0.35, 0.40) gives 13 and 12. On 100 names
# the loss 0.7 / 100 scaled by 1e6 is 6999.999999999999 in floating point, which
# exercises the integer scaling inside portfolio_gcd.
PORTFOLIOS = [(125, 0.40, 0.30), (125, 0.35, 0.40), (100, 0.40, 0.30)]

K1 = 0.03
K2 = 0.07


def recovery_rates(num_credits, rec_a, rec_b):
    num_a = num_credits // 2
    return np.array([rec_a] * num_a + [rec_b] * (num_credits - num_a))


def exact_tranche_surv_prob(k1, k2, surv_probs, recs, beta, z_max=8.0, num_z=201):
    """Tranche survival probability from the exact one-factor Gaussian copula loss
    distribution. The loss lattice is built with rational arithmetic so the units
    are exact integers, and the conditional distributions are integrated over the
    common factor on a grid with step 0.08."""

    num_credits = len(recs)
    loss_amounts = [(1 - Fraction(str(r))) / num_credits for r in recs]

    denom = 1
    for x in loss_amounts:
        denom = denom * x.denominator // gcd(denom, x.denominator)

    units = [int(x * denom) for x in loss_amounts]
    g = 0
    for u in units:
        g = gcd(g, u)
    units = [u // g for u in units]
    unit_loss = float(Fraction(g, denom))
    num_units = sum(units) + 1

    z = np.linspace(-z_max, z_max, num_z)
    weights = norm.pdf(z) * (z[1] - z[0])
    thresholds = norm.ppf(1.0 - surv_probs)
    cond_probs = norm.cdf((thresholds[None, :] - beta * z[:, None]) / np.sqrt(1.0 - beta**2))

    dbn = np.zeros((num_z, num_units))
    dbn[:, 0] = 1.0
    for i, u in enumerate(units):
        p = cond_probs[:, i][:, None]
        next_dbn = dbn * (1.0 - p)
        next_dbn[:, u:] += dbn[:, :-u] * p
        dbn = next_dbn
    dbn = weights @ dbn

    losses = np.arange(num_units) * unit_loss
    tranche_losses = np.minimum(losses, k2) - np.minimum(losses, k1)
    return 1.0 - np.sum(tranche_losses * dbn) / (k2 - k1)


########################################################################################


@pytest.mark.parametrize("num_credits, rec_a, rec_b", PORTFOLIOS)
def test_recursion_matches_exact_loss_lattice(num_credits, rec_a, rec_b):

    recs = recovery_rates(num_credits, rec_a, rec_b)
    surv_probs = np.full(num_credits, 0.97)
    beta = np.sqrt(0.3)
    beta_vector = np.full(num_credits, beta)

    q_rec = gauss_tranche_surv_prob_recursion(K1, K2, num_credits, surv_probs, recs, beta_vector, 200)
    q_exact = exact_tranche_surv_prob(K1, K2, surv_probs, recs, beta)

    # The recursion integrates with 200 midpoint steps on [-7, 7] and differs from the
    # exact value by at most 1.5e-8 on these portfolios
    assert q_rec == pytest.approx(q_exact, abs=1e-6)


@pytest.mark.parametrize("num_credits, rec_a, rec_b", PORTFOLIOS)
def test_recursion_matches_adjusted_binomial(num_credits, rec_a, rec_b):

    recs = recovery_rates(num_credits, rec_a, rec_b)
    surv_probs = np.full(num_credits, 0.97)
    beta_vector = np.full(num_credits, np.sqrt(0.3))

    q_rec = gauss_tranche_surv_prob_recursion(K1, K2, num_credits, surv_probs, recs, beta_vector, 200)
    q_adj = gauss_tranche_surv_prob_adj_binomial(K1, K2, num_credits, surv_probs, recs, beta_vector, 200)

    # The adjusted binomial approximation is within 1e-4 of the exact distribution here
    assert q_rec == pytest.approx(q_adj, abs=3e-4)


@pytest.mark.parametrize("rec_a, rec_b", [(0.40, 0.30), (0.35, 0.40)])
def test_tranche_value_with_two_recovery_rates(rec_a, rec_b):

    trade_dt = Date(1, 3, 2007)
    value_dt = trade_dt.add_days(1)
    libor_curve = build_ibor_curve(trade_dt)

    maturity_dts = [value_dt.next_cds_date(months) for months in (36, 60, 84, 120)]
    cds_spreads = (0.0012, 0.0025, 0.0034, 0.0046)

    def issuer_curve(recovery_rate):
        cds_contracts = [CDS(value_dt, dt, spd) for dt, spd in zip(maturity_dts, cds_spreads)]
        return CDSCurve(value_dt, cds_contracts, libor_curve, recovery_rate)

    issuer_curves = [issuer_curve(rec_a)] * 62 + [issuer_curve(rec_b)] * 63
    tranche = CDSTranche(value_dt, Date(20, 12, 2011), K1, K2, notional=1.0)

    par_spreads_bp = {}
    for method in (DefaultLossDbnAlgoTypes.RECURSION, DefaultLossDbnAlgoTypes.ADJUSTED_BINOMIAL):
        v = tranche.value_bc(value_dt, issuer_curves, 0.0, 0.0, 0.3, 0.3, 100, method)
        par_spreads_bp[method] = v[3] * 10000.0

    rec_bp = par_spreads_bp[DefaultLossDbnAlgoTypes.RECURSION]
    adj_bp = par_spreads_bp[DefaultLossDbnAlgoTypes.ADJUSTED_BINOMIAL]

    assert np.isfinite(rec_bp)
    assert rec_bp > 0.0
    # 121.283 bp against 121.272 bp for (0.40, 0.30) and 120.252 bp against 120.093 bp
    # for (0.35, 0.40): the adjusted binomial approximation is within 0.2 bp here
    assert rec_bp == pytest.approx(adj_bp, abs=0.5)
