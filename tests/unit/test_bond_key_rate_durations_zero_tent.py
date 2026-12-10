# Tests for Bond.key_rate_durations_zero_tent

import numpy as np

from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.bonds.bond import Bond

# 4.5% semi-annual bond maturing 15 May 2030, settled 1 September 2021, so the
# last cash flow falls 8.71 years out, between the 7y and 10y key rates.
ISSUE_DT = Date(15, 5, 2020)
MATURITY_DT = Date(15, 5, 2030)
SETTLE_DT = Date(1, 9, 2021)
COUPON = 0.045
FLAT_RATE = 0.04


def make_bond():
    return Bond(ISSUE_DT, MATURITY_DT, COUPON, FrequencyTypes.SEMI_ANNUAL, DayCountTypes.ACT_ACT_ICMA)


def parallel_zero_duration(bond, anchor_dt, settle_dt, rate, shift=1.0e-4):
    """Central-difference duration for a parallel shift of a flat continuous
    zero curve, priced with dirty_price_from_discount_curve only."""

    def price(r):
        curve = FlatDiscountCurve(anchor_dt, r, FrequencyTypes.CONTINUOUS)
        return bond.dirty_price_from_discount_curve(settle_dt, curve)

    return (price(rate - shift) - price(rate + shift)) / (2.0 * shift * price(rate))


def test_zero_tent_krds_sum_to_parallel_zero_duration():
    """The tent weights sum to one at every maturity, so the key rate durations
    must add up to the duration for a parallel shift of the continuous zero
    curve. On master the method raises AttributeError before returning."""

    bond = make_bond()
    curve = FlatDiscountCurve(SETTLE_DT, FLAT_RATE, FrequencyTypes.CONTINUOUS)

    tenors, krds = bond.key_rate_durations_zero_tent(SETTLE_DT, curve)

    assert np.allclose(tenors, [0.5, 1, 2, 3, 5, 7, 10, 20, 30])
    assert krds.shape == (9,)
    assert np.all(np.isfinite(krds))
    assert np.all(krds >= 0.0)

    # the 20y and 30y tents are zero everywhere up to 10y, beyond the last flow
    assert krds[7] == 0.0
    assert krds[8] == 0.0

    # the 7y and 10y nodes bracket the maturity flow and carry most of the risk
    assert krds[5] > 3.0
    assert krds[6] > 3.0

    parallel = parallel_zero_duration(bond, SETTLE_DT, SETTLE_DT, FLAT_RATE)
    assert abs(parallel - 7.2359) < 1.0e-4

    # the two central differences differ only by their O(shift^2) terms; the
    # observed gap is 6e-7 for a 1bp shift
    assert abs(krds.sum() - parallel) < 1.0e-5

    # for a flat continuous curve this is a Macaulay duration; the bond's own
    # yield-based Macaulay duration measures time in coupon periods rather than
    # ACT/365 years, which is worth about 7e-4 here. The modified duration,
    # which the par-rate key_rate_durations sum to, is 0.14 lower.
    ytm = bond.yield_to_maturity(SETTLE_DT, bond.clean_price_from_discount_curve(SETTLE_DT, curve))
    assert abs(krds.sum() - bond.macaulay_duration(SETTLE_DT, ytm)) < 1.0e-2


def test_zero_tent_krds_do_not_depend_on_curve_anchor():
    """With the curve anchored before settlement the bumped curve must still
    agree with the base curve at the settlement date, otherwise the bumped
    prices are rebased to a different date than the base price and every
    KRD is scaled by df(settle)."""

    bond = make_bond()
    curve_at_settle = FlatDiscountCurve(SETTLE_DT, FLAT_RATE, FrequencyTypes.CONTINUOUS)
    anchor_dt = Date(30, 8, 2021)
    curve_before = FlatDiscountCurve(anchor_dt, FLAT_RATE, FrequencyTypes.CONTINUOUS)
    assert curve_before.df(SETTLE_DT) < 0.9998

    _, krds_at_settle = bond.key_rate_durations_zero_tent(SETTLE_DT, curve_at_settle)
    _, krds_before = bond.key_rate_durations_zero_tent(SETTLE_DT, curve_before)

    # same forward curve from settlement, so the same risk; only rounding differs
    assert np.allclose(krds_before, krds_at_settle, rtol=0.0, atol=1.0e-9)

    parallel = parallel_zero_duration(bond, anchor_dt, SETTLE_DT, FLAT_RATE)
    assert abs(krds_before.sum() - parallel) < 1.0e-5


def test_zero_tent_krds_with_custom_tenors():
    """Fewer nodes redistribute the risk but the total is unchanged."""

    bond = make_bond()
    curve = FlatDiscountCurve(SETTLE_DT, FLAT_RATE, FrequencyTypes.CONTINUOUS)
    parallel = parallel_zero_duration(bond, SETTLE_DT, SETTLE_DT, FLAT_RATE)

    tenors, krds = bond.key_rate_durations_zero_tent(SETTLE_DT, curve, key_rate_tenors=[1.0, 5.0, 10.0])

    assert np.allclose(tenors, [1.0, 5.0, 10.0])
    assert np.all(krds > 0.0)
    assert abs(krds.sum() - parallel) < 1.0e-5

    # a single flow at maturity sits between 5y and 10y, so the 10y node
    # dominates and the 1y node sees only the first few coupons
    assert krds[2] > krds[1] > krds[0]
