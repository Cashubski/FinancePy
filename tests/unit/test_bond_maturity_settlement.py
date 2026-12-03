"""Settlement on a bond's maturity date falls in the final coupon period, whatever was
called before, and calc_ror credits the coupons the way the dirty prices do."""

import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.bonds.bond import Bond, YTMCalcType
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes

ISSUE_DT = Date(15, 1, 2025)
MATURITY_DT = Date(15, 1, 2030)
YTM = 0.05

########################################################################################


def _bond(ex_div_days=0):
    return Bond(
        ISSUE_DT,
        MATURITY_DT,
        0.04,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        ex_div_days,
    )


EARLIER_DTS = [None, Date(1, 3, 2027), Date(1, 12, 2029)]
EARLIER_IDS = ["new_bond", "after_2027_call", "after_final_period_call"]

########################################################################################


@pytest.mark.parametrize("earlier_dt", EARLIER_DTS, ids=EARLIER_IDS)
@pytest.mark.parametrize(
    "ex_div_days, accrued, dirty_price",
    [(0, 2.0, 102.0), (7, 0.0, 100.0)],
    ids=["no_ex_div", "ex_div"],
)
def test_settlement_on_maturity(earlier_dt, ex_div_days, accrued, dirty_price):

    # The final coupon period runs from 15 Jul 2029 to 15 Jan 2030
    bond = _bond(ex_div_days)
    if earlier_dt is not None:
        bond.accrued_interest(earlier_dt, 100.0)
    computed_accrued = bond.accrued_interest(MATURITY_DT, 100.0)

    bond = _bond(ex_div_days)
    if earlier_dt is not None:
        bond.accrued_interest(earlier_dt, 100.0)
    computed_dirty_price = bond.dirty_price_from_ytm(MATURITY_DT, YTM)

    assert computed_accrued == pytest.approx(accrued)
    assert computed_dirty_price == pytest.approx(dirty_price)
    assert computed_dirty_price - computed_accrued == pytest.approx(100.0)


########################################################################################


@pytest.mark.parametrize("earlier_dt", EARLIER_DTS, ids=EARLIER_IDS)
@pytest.mark.parametrize(
    "ex_div_days, dirty_price",
    [(0, 102.0), (7, 100.0)],
    ids=["no_ex_div", "ex_div"],
)
def test_curve_prices_on_maturity(earlier_dt, ex_div_days, dirty_price):

    # The flows paid on the maturity date are owed, as in dirty_price_from_ytm, and
    # are discounted to the settlement date, so the anchor of the curves cancels out
    discount_curve = FlatDiscountCurve(ISSUE_DT, 0.05)
    survival_curve = FlatDiscountCurve(ISSUE_DT, 0.02)

    def bond():
        b = _bond(ex_div_days)
        if earlier_dt is not None:
            b.accrued_interest(earlier_dt, 100.0)
        return b

    dirty_prices = [
        bond().dirty_price_from_discount_curve(MATURITY_DT, discount_curve),
        bond().dirty_price_from_oas(MATURITY_DT, discount_curve, 0.01),
        bond().dirty_price_from_survival_curve(MATURITY_DT, discount_curve, survival_curve, 0.4),
    ]
    clean_prices = [
        bond().clean_price_from_discount_curve(MATURITY_DT, discount_curve),
        bond().clean_price_from_survival_curve(MATURITY_DT, discount_curve, survival_curve, 0.4),
    ]

    assert dirty_prices == pytest.approx([dirty_price] * 3)
    assert clean_prices == pytest.approx([100.0] * 2)


########################################################################################


def test_yields_and_spreads_on_maturity_raise():

    # The price no longer depends on a yield or spread on the maturity date
    bond = _bond()
    discount_curve = FlatDiscountCurve(ISSUE_DT, 0.05)

    with pytest.raises(FinError, match="on the maturity date"):
        bond.yield_to_maturity(MATURITY_DT, 100.0)

    with pytest.raises(FinError, match="on the maturity date"):
        bond.option_adjusted_spread(MATURITY_DT, 100.0, discount_curve)

    with pytest.raises(FinError, match="on the maturity date"):
        bond.z_spread(MATURITY_DT, 100.0, discount_curve)


########################################################################################


@pytest.mark.parametrize("earlier_dt", EARLIER_DTS[:2], ids=EARLIER_IDS[:2])
def test_settlement_after_maturity_raises(earlier_dt):

    bond = _bond()
    if earlier_dt is not None:
        bond.accrued_interest(earlier_dt, 100.0)

    with pytest.raises(FinError, match="after maturity date"):
        bond.accrued_interest(Date(20, 1, 2030), 100.0)


########################################################################################


@pytest.mark.parametrize(
    "ex_div_days, buy_dt, sell_dt, num_cpns",
    [
        (0, Date(1, 3, 2027), MATURITY_DT, 5),
        (0, Date(15, 1, 2029), MATURITY_DT, 1),
        (0, Date(15, 1, 2027), Date(1, 3, 2028), 2),
        (0, Date(1, 3, 2027), Date(15, 1, 2029), 4),
        (7, Date(1, 3, 2027), MATURITY_DT, 6),
        (7, Date(15, 1, 2029), MATURITY_DT, 2),
        (7, Date(15, 1, 2027), Date(8, 7, 2027), 1),
        (7, Date(8, 7, 2027), Date(15, 7, 2027), 0),
    ],
    ids=[
        "held_to_maturity",
        "bought_on_coupon_date_held_to_maturity",
        "bought_on_coupon_date",
        "sold_on_coupon_date",
        "ex_div_held_to_maturity",
        "ex_div_bought_on_coupon_date_held_to_maturity",
        "ex_div_sold_after_ex_div_date",
        "ex_div_bought_after_ex_div_date",
    ],
)
def test_rate_of_return_coupons(ex_div_days, buy_dt, sell_dt, num_cpns):

    # A settlement on or after a coupon date, or after its ex-dividend date (6 Jul
    # 2027 and 4 Jan 2030 here), leaves that coupon to the seller. So the holder
    # receives the num_cpns coupons of 2 that the buy price includes and the sell
    # price does not. On the maturity date the sell price includes the final coupon
    # unless the bond is ex-dividend.
    convention = YTMCalcType.US_STREET
    buy_price = _bond(ex_div_days).dirty_price_from_ytm(buy_dt, YTM, convention)

    if sell_dt == MATURITY_DT:
        sell_price = 100.0 if ex_div_days > 0 else 102.0
    else:
        sell_price = _bond(ex_div_days).dirty_price_from_ytm(sell_dt, YTM, convention)

    _, _, pnl = _bond(ex_div_days).calc_ror(buy_dt, sell_dt, YTM, YTM, convention)

    assert pnl == pytest.approx(2.0 * num_cpns + sell_price - buy_price)


########################################################################################


@pytest.mark.parametrize("ex_div_days", [0, 7], ids=["no_ex_div", "ex_div"])
@pytest.mark.parametrize(
    "first_fwd_dt, last_fwd_dt",
    [
        (Date(10, 7, 2029), Date(20, 7, 2029)),
        (Date(28, 12, 2029), MATURITY_DT),
    ],
    ids=["sunday_coupon_date", "final_coupon_period"],
)
def test_forward_price_moves_smoothly(ex_div_days, first_fwd_dt, last_fwd_dt):

    # From one forward date to the next, the forward clean price only moves by a
    # day of repo carry and accrual. Crediting the seller with a coupon that the
    # forward price also includes, or not crediting one the seller keeps, would
    # move it by a whole coupon of 2. The 15 Jul 2029 coupon falls on a Sunday and
    # is paid on the Monday, the final coupon's ex-dividend date is 4 Jan 2030 when
    # there are 7 ex-dividend days, and the final coupon is paid on the maturity date
    settle_dt = Date(1, 3, 2027)

    fwd_dts = [first_fwd_dt.add_days(n) for n in range(int(last_fwd_dt - first_fwd_dt) + 1)]
    prices = [_bond(ex_div_days).forward_price(settle_dt, dt, 100.0, 0.03) for dt in fwd_dts]
    moves = [abs(b - a) for a, b in zip(prices, prices[1:])]

    assert max(moves) < 0.01
