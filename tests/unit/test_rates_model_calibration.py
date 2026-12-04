import numpy as np
import pytest

from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import SwapTypes
from financepy.products.rates.ibor_cap_floor import IborCapFloor
from financepy.utils.global_types import CapFloorTypes
from financepy.products.rates.ibor_swaption import IborSwaption
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.bachelier import Bachelier
from financepy.models.bk_tree import BKTree
from financepy.models.hw_tree import HWTree
from financepy.market.volatility.rates_model_calibration import (
    ModelCalibrationSpec,
    RatesModelCalibration,
)

VALUE_DT = Date(1, 1, 2020)
CURVE = FlatDiscountCurve(VALUE_DT, 0.03)


def swaptions():
    """Payer and receiver swaptions at 3% on a range of expiries and tenors."""
    instruments = []
    for expiry_years, maturity_years in [(1, 3), (1, 6), (2, 7), (3, 8), (5, 10), (7, 10)]:
        for swap_type in (SwapTypes.PAY, SwapTypes.RECEIVE):
            instruments.append(
                IborSwaption(
                    VALUE_DT,
                    VALUE_DT.add_years(expiry_years),
                    VALUE_DT.add_years(maturity_years),
                    swap_type,
                    0.03,
                    FrequencyTypes.ANNUAL,
                    DayCountTypes.ACT_365F,
                )
            )
    return instruments


def prices(instruments, model):
    return [inst.value(VALUE_DT, CURVE, model) for inst in instruments]


def test_hw_recovers_parameters_from_swaption_prices():
    instruments = swaptions()
    true_model = HWTree(0.012, 0.08)
    calibration = RatesModelCalibration(VALUE_DT, CURVE, instruments, prices(instruments, true_model), HWTree)

    assert isinstance(calibration.model, HWTree)
    np.testing.assert_allclose([calibration.model.sigma, calibration.model.a], [0.012, 0.08], rtol=1e-8)
    assert calibration.check_calibration(verbose=False) < 1e-10


def test_hw_recovers_parameters_from_cap_and_floor_prices():
    instruments = [
        IborCapFloor(VALUE_DT, tenor, opt_type, strike)
        for tenor in ("2Y", "5Y", "10Y")
        for opt_type, strike in ((CapFloorTypes.CAP, 0.035), (CapFloorTypes.FLOOR, 0.025))
    ]
    true_model = HWTree(0.009, 0.03)
    calibration = RatesModelCalibration(VALUE_DT, CURVE, instruments, prices(instruments, true_model), HWTree)

    np.testing.assert_allclose([calibration.params["sigma"], calibration.params["a"]], [0.009, 0.03], rtol=1e-8)


def test_hw_with_fixed_mean_reversion_fits_sigma_only():
    instruments = swaptions()
    market = prices(instruments, HWTree(0.012, 0.08))
    calibration = RatesModelCalibration(VALUE_DT, CURVE, instruments, market, HWTree, fixed_params={"a": 0.08})

    assert calibration.free_names == ["sigma"]
    assert calibration.model.a == 0.08
    assert calibration.params["sigma"] == pytest.approx(0.012, rel=1e-8)


def test_hw_starting_point_and_weights_do_not_change_an_exact_fit():
    instruments = swaptions()
    market = prices(instruments, HWTree(0.012, 0.08))
    calibration = RatesModelCalibration(
        VALUE_DT,
        CURVE,
        instruments,
        market,
        HWTree,
        initial_params={"sigma": 0.03, "a": 0.4},
        weights=np.ones(len(instruments)),
    )

    np.testing.assert_allclose([calibration.params["sigma"], calibration.params["a"]], [0.012, 0.08], rtol=1e-7)


def test_hw_fit_to_prices_from_another_model_minimises_the_errors():
    # Normal vols that HW cannot match exactly: the fit is a compromise inside
    # the bounds, so moving either parameter must increase the weighted
    # squared error.
    instruments = swaptions()
    normal_vols = 0.010 - 0.0002 * np.arange(len(instruments))
    market = np.array([inst.value(VALUE_DT, CURVE, Bachelier(vol)) for inst, vol in zip(instruments, normal_vols)])
    calibration = RatesModelCalibration(VALUE_DT, CURVE, instruments, market, HWTree)

    def cost(sigma, a):
        model_prices = np.array(prices(instruments, HWTree(sigma, a)))
        return np.sum(((model_prices - market) / market) ** 2)

    sigma, a = calibration.params["sigma"], calibration.params["a"]
    assert sigma > 1e-4 and a > 1e-2
    best = cost(sigma, a)
    assert best == pytest.approx(len(instruments) * calibration.rms_weighted_error**2, rel=1e-9)
    for d_sigma, d_a in ((1e-4, 0), (-1e-4, 0), (0, 1e-3), (0, -1e-3)):
        assert cost(sigma + d_sigma, a + d_a) > best


def test_spec_calibrates_a_model_without_a_registered_spec():
    spec = ModelCalibrationSpec(
        Bachelier, param_names=("volatility",), lower_bounds=(1e-6,), upper_bounds=(1.0,), initial_values=(0.02,)
    )
    instruments = swaptions()
    calibration = RatesModelCalibration(VALUE_DT, CURVE, instruments, prices(instruments, Bachelier(0.0095)), spec)

    assert isinstance(calibration.model, Bachelier)
    assert calibration.params["volatility"] == pytest.approx(0.0095, rel=1e-8)


def test_bad_inputs_raise():
    instruments = swaptions()
    market = prices(instruments, HWTree(0.012, 0.08))

    with pytest.raises(FinError):
        RatesModelCalibration(VALUE_DT, CURVE, instruments, market, BKTree)
    with pytest.raises(FinError):
        RatesModelCalibration(VALUE_DT, CURVE, instruments, market[:-1], HWTree)
    with pytest.raises(FinError):
        RatesModelCalibration(VALUE_DT, CURVE, instruments[:1], market[:1], HWTree)
    with pytest.raises(FinError):
        RatesModelCalibration(VALUE_DT, CURVE, instruments, market, HWTree, fixed_params={"b": 0.1})
    with pytest.raises(FinError):
        RatesModelCalibration(VALUE_DT, CURVE, instruments, market, HWTree, fixed_params={"sigma": 0.01, "a": 0.1})
    with pytest.raises(FinError):
        RatesModelCalibration(VALUE_DT, CURVE, instruments, market, HWTree, initial_params={"sigma": -0.01})
    with pytest.raises(FinError):
        RatesModelCalibration(VALUE_DT, CURVE, instruments, [0.0] * len(instruments), HWTree)
    with pytest.raises(FinError):
        ModelCalibrationSpec(HWTree, ("sigma", "a"), (0.0, 0.0), (1.0,), (0.01, 0.05))
