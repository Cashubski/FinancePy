"""The short rate trees must end on the last payment date. When the maturity
date falls on a weekend, the final coupon and the principal are paid on the
next business day and must be discounted to that date."""

import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.bdt_tree import BDTTree
from financepy.models.bk_tree import BKTree
from financepy.models.black import Black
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

# Saturday 2 March and Sunday 3 March 2030 are both paid on Monday 4 March
WEEKEND_BOND_MATURITIES = [Date(2, 3, 2030), Date(3, 3, 2030)]


def zero_vol_models(num_steps):
    return [
        HWTree(1e-8, 0.1, num_steps),
        BKTree(1e-6, 0.1, num_steps),
        BDTTree(1e-6, num_steps),
    ]


def model_id(model):
    return type(model).__name__


########################################################################################


@pytest.mark.parametrize("maturity_dt", WEEKEND_BOND_MATURITIES)
@pytest.mark.parametrize(
    "model",
    [HWTree(0.01, 0.05, 100), BKTree(0.2, 0.05, 100), BDTTree(0.2, 100)],
    ids=model_id,
)
def test_bond_without_options_prices_off_the_curve(maturity_dt, model):
    """With no call or put the tree must return the discount curve price."""

    settle_dt = Date(3, 12, 2024)
    curve = FlatDiscountCurve(settle_dt, 0.05)
    issue_dt = Date(maturity_dt.d, 3, 2020)

    bond = BondEmbeddedOption(
        issue_dt, maturity_dt, 0.05, FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA, [], np.array([]), [], np.array([]),
    )

    v_with_option, v_bond = bond.value(settle_dt, curve, model)
    expected = bond.bond.dirty_price_from_discount_curve(settle_dt, curve)

    assert bond.bond.payment_dts[-1] == Date(4, 3, 2030)
    assert v_bond == pytest.approx(expected, abs=1e-6)
    assert v_with_option == pytest.approx(expected, abs=1e-6)


########################################################################################


@pytest.mark.parametrize("maturity_dt", WEEKEND_BOND_MATURITIES)
@pytest.mark.parametrize("model", zero_vol_models(100)[1:], ids=model_id)
def test_zero_volatility_bond_option_is_its_discounted_intrinsic(maturity_dt, model):
    """The valuation date is put as far before the expiry as the expiry is
    before the last payment, so the expiry lies on a tree node. HWTree is
    left out as it prices the bond at expiry from closed form zero coupon
    bond prices, not from flows placed on its tree."""

    bond = Bond(
        Date(maturity_dt.d, 3, 2020), maturity_dt, 0.05,
        FrequencyTypes.SEMI_ANNUAL, DayCountTypes.ACT_ACT_ICMA,
    )
    expiry_dt = Date(maturity_dt.d, 9, 2027)
    last_dt = bond.payment_dts[-1]
    assert expiry_dt in bond.payment_dts
    value_dt = expiry_dt.add_days(-(last_dt - expiry_dt))
    curve = FlatDiscountCurve(value_dt, 0.05)

    # Clean forward price on a coupon date, net of the coupon paid that day
    flows_pv = sum(
        amount * bond.par * curve.df(dt)
        for dt, amount in zip(bond.payment_dts[1:], bond.flow_amounts[1:])
        if dt > expiry_dt
    )
    flows_pv += bond.par * curve.df(last_dt)
    df_expiry = curve.df(expiry_dt)
    fwd_price = flows_pv / df_expiry

    for strike in [95.0, 105.0]:
        call = BondOption(bond, expiry_dt, strike, OptionTypes.EUROPEAN_CALL)
        put = BondOption(bond, expiry_dt, strike, OptionTypes.EUROPEAN_PUT)
        assert call.value(value_dt, curve, model) == pytest.approx(
            max(fwd_price - strike, 0.0) * df_expiry, abs=1e-5)
        assert put.value(value_dt, curve, model) == pytest.approx(
            max(strike - fwd_price, 0.0) * df_expiry, abs=1e-5)


########################################################################################


# Swaps from 3 March 2027 to Saturday 3 March 2029 and from 4 March 2027 to
# Sunday 4 March 2029. Both pay their last coupon on Monday 5 March 2029.
WEEKEND_SWAPS = [(Date(3, 3, 2027), Date(3, 3, 2029)), (Date(4, 3, 2027), Date(4, 3, 2029))]


def swaption_inputs(exercise_dt):
    """Valuation date and curve that put the exercise date on a tree node."""

    last_dt = Date(5, 3, 2029)
    value_dt = exercise_dt.add_days(-(last_dt - exercise_dt))
    return value_dt, FlatDiscountCurve(value_dt, 0.05)


@pytest.mark.parametrize("exercise_dt, maturity_dt", WEEKEND_SWAPS)
@pytest.mark.parametrize("model", zero_vol_models(100), ids=model_id)
@pytest.mark.parametrize("swap_type, strike", [(SwapTypes.PAY, 0.04), (SwapTypes.RECEIVE, 0.06)])
def test_zero_volatility_swaption_trees_match_black(exercise_dt, maturity_dt, model, swap_type, strike):

    value_dt, curve = swaption_inputs(exercise_dt)

    args = (exercise_dt, maturity_dt, swap_type)
    terms = (strike, FrequencyTypes.SEMI_ANNUAL, DayCountTypes.THIRTY_E_360)
    european = IborSwaption(value_dt, *args, *terms)
    expected = european.value(value_dt, curve, Black(1e-9))
    assert european.underlying_swap.fixed_leg.payment_dts[-1] == Date(5, 3, 2029)

    # HWTree values the European swaption analytically, not on its tree
    if not isinstance(model, HWTree):
        assert european.value(value_dt, curve, model) == pytest.approx(expected, abs=1e-3)

    bermudan = IborBermudanSwaption(value_dt, *args, ExerciseTypes.EUROPEAN, *terms)
    assert bermudan.value(value_dt, curve, model) == pytest.approx(expected, abs=1e-3)


########################################################################################


def test_last_payment_after_the_last_tree_step_does_not_raise():
    """With fine steps the Monday payment fell beyond the end of a tree that
    stopped on the Saturday maturity date."""

    exercise_dt = Date(3, 3, 2028)
    maturity_dt = Date(3, 3, 2029)
    value_dt = exercise_dt.add_days(-(Date(5, 3, 2029) - exercise_dt))
    curve = FlatDiscountCurve(value_dt, 0.05)

    swaption = IborBermudanSwaption(
        value_dt, exercise_dt, maturity_dt, SwapTypes.PAY, ExerciseTypes.EUROPEAN,
        0.04, FrequencyTypes.SEMI_ANNUAL, DayCountTypes.THIRTY_E_360,
    )
    expected = IborSwaption(
        value_dt, exercise_dt, maturity_dt, SwapTypes.PAY, 0.04,
        FrequencyTypes.SEMI_ANNUAL, DayCountTypes.THIRTY_E_360,
    ).value(value_dt, curve, Black(1e-9))

    value = swaption.value(value_dt, curve, BKTree(1e-6, 0.1, 600))
    assert value == pytest.approx(expected, abs=1e-3)
