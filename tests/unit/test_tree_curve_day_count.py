import numpy as np
import pytest

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.models.bdt_tree import BDTTree
from financepy.models.bk_tree import BKTree
from financepy.models.hw_tree import HWTree
from financepy.products.bonds.bond import Bond
from financepy.products.bonds.bond_embedded_option import BondEmbeddedOption
from financepy.products.bonds.bond_option import BondOption
from financepy.products.rates.ibor_bermudan_swaption import IborBermudanSwaption
from financepy.products.rates.ibor_swaption import IborSwaption
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import ExerciseTypes, OptionTypes, SwapTypes

VALUE_DT = Date(4, 3, 2024)
SETTLE_DT = VALUE_DT.add_weekdays(2)

KNOT_DTS = [VALUE_DT.add_tenor(t) for t in ["6M", "1Y", "2Y", "5Y", "10Y", "15Y"]]
KNOT_DFS = [0.984, 0.967, 0.932, 0.818, 0.640, 0.505]


def curves():
    """The same discount factors on the same dates, with times measured on
    two different day count clocks. Every price should be the same."""

    return [
        DiscountCurve(VALUE_DT, KNOT_DTS, KNOT_DFS, curve_dc_type=dc_type)
        for dc_type in (DayCountTypes.ACT_365F, DayCountTypes.ACT_360)
    ]


def models():
    return [
        HWTree(0.01, 0.05, 200),
        BKTree(0.2, 0.05, 200),
        BDTTree(0.2, 200),
    ]


@pytest.mark.parametrize("model_index", [1, 2])
def test_european_swaption_tree_ignores_curve_day_count(model_index):

    swaption = IborSwaption(
        SETTLE_DT,
        SETTLE_DT.add_tenor("2Y"),
        SETTLE_DT.add_tenor("10Y"),
        SwapTypes.PAY,
        0.045,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.THIRTY_E_360,
    )

    v365, v360 = (swaption.value(VALUE_DT, c, models()[model_index]) for c in curves())
    assert v360 == pytest.approx(v365, rel=1e-9)


@pytest.mark.parametrize("model_index", [0, 1, 2])
def test_bermudan_swaption_ignores_curve_day_count(model_index):

    swaption = IborBermudanSwaption(
        SETTLE_DT,
        SETTLE_DT.add_tenor("2Y"),
        SETTLE_DT.add_tenor("10Y"),
        SwapTypes.PAY,
        ExerciseTypes.BERMUDAN,
        0.045,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.THIRTY_E_360,
    )

    v365, v360 = (swaption.value(VALUE_DT, c, models()[model_index]) for c in curves())
    assert v360 == pytest.approx(v365, rel=1e-9)


@pytest.mark.parametrize("model_index", [0, 1, 2])
def test_bond_option_ignores_curve_day_count(model_index):

    bond = Bond(
        Date(1, 1, 2020),
        Date(1, 1, 2034),
        0.05,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
    )
    option = BondOption(bond, Date(4, 3, 2026), 100.0, OptionTypes.EUROPEAN_CALL)

    v365, v360 = (option.value(VALUE_DT, c, models()[model_index]) for c in curves())
    assert v360 == pytest.approx(v365, rel=1e-9)


@pytest.mark.parametrize("model_index", [0, 1, 2])
def test_callable_bond_ignores_curve_day_count(model_index):

    bond = BondEmbeddedOption(
        Date(1, 1, 2020),
        Date(1, 1, 2034),
        0.05,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        [Date(1, 1, 2028), Date(1, 1, 2030)],
        np.array([100.0, 100.0]),
        [],
        np.array([]),
    )

    v365, v360 = (bond.value(VALUE_DT, c, models()[model_index]) for c in curves())
    assert v360 == pytest.approx(v365, rel=1e-9)
