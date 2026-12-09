"""Voluntary prepayments from a homogeneous pool of level-payment loans."""

import numpy as np
import pytest

from financepy.products.bonds.bond_mortgage import BondMortgage, BondMortgageTypes
from financepy.utils.date import Date
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes


def pool(years=1, frequency=FrequencyTypes.MONTHLY):
    return BondMortgage(Date(1, 1, 2025), Date(1, 1, 2025 + years),
                        120000.0, freq_type=frequency)


@pytest.mark.parametrize("rate", [-0.01, 0.0, 1.e-14, 0.0425])
@pytest.mark.parametrize("frequency", [FrequencyTypes.MONTHLY, FrequencyTypes.QUARTERLY])
def test_prepayment_survival_against_original_loans(rate, frequency):
    mortgage = pool(2, frequency)
    mortgage.generate_flows(rate, BondMortgageTypes.REPAYMENT)
    n = len(mortgage.total_flows) - 1
    f = n // 2
    cpr = np.linspace(0.01, 0.25, n)
    frame = mortgage.prepayment_schedule(rate, cpr)
    # Independently thin the original contractual loan schedule by the
    # surviving share, rather than recalculating payments on the pool.
    surv_end = np.cumprod((1.0 - cpr) ** (1.0 / f))
    surv_start = np.r_[1.0, surv_end[:-1]]
    b = np.array(mortgage.principal_remaining[1:])
    np.testing.assert_allclose(frame.interest, surv_start * mortgage.interest_flows[1:])
    np.testing.assert_allclose(frame.scheduled_principal,
                               surv_start * mortgage.principal_flows[1:])
    np.testing.assert_allclose(frame.prepayment, (surv_start - surv_end) * b,
                               rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(frame.balance, surv_end * b, atol=1e-8)
    np.testing.assert_allclose(frame.total_flow,
                               frame.interest + frame.scheduled_principal + frame.prepayment)
    assert sum(frame.scheduled_principal + frame.prepayment) == pytest.approx(120000)
    assert list(frame.payment_date) == mortgage.schedule.adjusted_dts[1:]


def test_full_prepayment_after_scheduled_principal():
    mortgage = pool()
    frame = mortgage.prepayment_schedule(0.0, [0.0, 1.0] + [0.0]*10)
    assert list(frame.scheduled_principal[:2]) == pytest.approx([10000, 10000])
    assert list(frame.prepayment[:2]) == pytest.approx([0, 100000])
    assert list(frame.balance[:2]) == pytest.approx([110000, 0])
    assert all(frame.total_flow[2:] == 0)
    assert mortgage.principal_remaining is None


def test_tiny_prepayment_rate_not_rounded_away():
    frame = pool().prepayment_schedule(0.0, 1e-20)
    assert frame.prepayment.iloc[0] == pytest.approx(110000 * 1e-20 / 12, rel=1e-14, abs=0)


@pytest.mark.parametrize("invalid", [[0.2], [[0.2]]*12, -0.01, 1.01, float("nan")])
def test_invalid_prepayment_speeds(invalid):
    with pytest.raises(FinError):
        pool().prepayment_schedule(0.04, invalid)


def test_sifma_seasoned_ginnie_mae_pool():
    # SIFMA Uniform Practices, Chapter SF, pp. 7-8, 17th loan month.
    # https://www.sifma.org/wp-content/uploads/2017/08/chsf.pdf
    start = Date(1, 6, 1989)
    mortgage = BondMortgage(start, start.add_months(344), 0.85150625)
    first = mortgage.prepayment_schedule(0.095, 0.051).iloc[0]
    assert first.scheduled_principal == pytest.approx(0.00047916, abs=5e-9, rel=0)
    assert first.prepayment == pytest.approx(0.00370427, abs=5e-9, rel=0)
    assert first.balance == pytest.approx(0.84732282, abs=5e-9, rel=0)
