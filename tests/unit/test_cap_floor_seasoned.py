import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.bachelier import Bachelier
from financepy.models.black import Black
from financepy.models.hw_tree import HWTree
from financepy.products.rates.ibor_cap_floor import IborCapFloor
from financepy.utils.date import Date
from financepy.utils.day_count import DayCount, DayCountTypes
from financepy.utils.global_types import CapFloorTypes

# A cap or floor traded two years before the valuation date. The caplets paid
# before the valuation date are worth nothing, and the current period's rate
# is the last fixing, so the contract is worth the same as one described from
# the start of the current period.

VALUE_DT = Date(2, 7, 2025)
TRADE_START_DT = Date(16, 6, 2023)
CURRENT_START_DT = Date(16, 6, 2025)
MATURITY_DT = Date(16, 6, 2028)
STRIKE = 0.03
LAST_FIXING = 0.035


@pytest.mark.parametrize("opt_type", [CapFloorTypes.CAP, CapFloorTypes.FLOOR])
@pytest.mark.parametrize("model", [Black(0.20), Bachelier(0.008), HWTree(0.01, 0.05)])
def test_seasoned_cap_floor_matches_current_period_description(opt_type, model):
    curve = FlatDiscountCurve(VALUE_DT, 0.04)

    seasoned = IborCapFloor(TRADE_START_DT, MATURITY_DT, opt_type, STRIKE, LAST_FIXING)
    current = IborCapFloor(CURRENT_START_DT, MATURITY_DT, opt_type, STRIKE, LAST_FIXING)

    assert seasoned.value(VALUE_DT, curve, model) == pytest.approx(
        current.value(VALUE_DT, curve, model), abs=1e-6
    )


def test_seasoned_cap_values_current_caplet_from_last_fixing():
    curve = FlatDiscountCurve(VALUE_DT, 0.04)
    cap = IborCapFloor(TRADE_START_DT, MATURITY_DT, CapFloorTypes.CAP, STRIKE, LAST_FIXING)

    cap.value(VALUE_DT, curve, Black(0.20))

    paid = [i for i, dt in enumerate(cap.caplet_floorlet_dates) if 0 < i and dt <= VALUE_DT]
    assert all(cap.caplet_floorlet_values[i] == 0.0 for i in paid)

    i = paid[-1] + 1
    start_dt = cap.caplet_floorlet_dates[i - 1]
    end_dt = cap.caplet_floorlet_dates[i]
    alpha = DayCount(DayCountTypes.THIRTY_E_360_ISDA).year_frac(start_dt, end_dt)[0]
    expected = 1e6 * alpha * (LAST_FIXING - STRIKE) * curve.df(end_dt)
    assert cap.caplet_floorlet_values[i] == pytest.approx(expected, abs=1e-6)


def test_cap_floor_after_maturity_is_worth_nothing():
    value_dt = Date(1, 7, 2028)
    curve = FlatDiscountCurve(value_dt, 0.04)
    cap = IborCapFloor(TRADE_START_DT, MATURITY_DT, CapFloorTypes.CAP, STRIKE, LAST_FIXING)

    assert cap.value(value_dt, curve, Black(0.20)) == 0.0
