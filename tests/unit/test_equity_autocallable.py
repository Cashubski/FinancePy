import numpy as np
import pytest

from financepy.utils.date import Date
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import BarrierTypes, DigitalOptionTypes, KnockInTypes, OptionTypes
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.products.equity.equity_autocallable import EquityAutocallable
from financepy.products.equity.equity_barrier_option import EquityBarrierOption
from financepy.products.equity.equity_digital_option import EquityDigitalOption

START_DT = Date(1, 2, 2021)
MATURITY_DT = Date(1, 2, 2024)
S0 = 100.0
DISCOUNT_CURVE = FlatDiscountCurve(START_DT, 0.03)
DIVIDEND_CURVE = FlatDiscountCurve(START_DT, 0.01)
MODEL = BlackScholes(0.25)


def note(**kwargs):
    return EquityAutocallable(START_DT, MATURITY_DT, FrequencyTypes.QUARTERLY, **kwargs)


def value(product, model=MODEL):
    return product.value_mc(START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, model)


def assert_close_mc(result, expected):
    # Within four standard errors, plus a small absolute tolerance
    assert abs(result.value - expected) < 4.0 * result.std_err + 1.0e-4


def test_never_called_without_coupons_is_a_zero_coupon_bond():
    product = note(coupon=0.0, autocall_barrier=np.inf)
    result = value(product)
    assert result.value == pytest.approx(DISCOUNT_CURVE.df(product.observation_dts[-1]), abs=1e-14)
    assert result.std_err == pytest.approx(0.0, abs=1e-14)


def test_called_on_the_first_date():
    product = note(coupon=0.02, autocall_barrier=0.0, notional=1000.0)
    result = value(product)
    assert result.value == pytest.approx(1020.0 * DISCOUNT_CURVE.df(product.observation_dts[0]), abs=1e-10)


def test_continuous_knock_in_matches_down_and_in_put():
    # Never called and no coupons: notional at maturity minus a down-and-in put
    # struck at the initial price, per unit of the initial price.
    product = note(coupon=0.0, autocall_barrier=np.inf, knock_in_barrier=0.7)
    expiry_dt = product.observation_dts[-1]
    put = EquityBarrierOption(expiry_dt, S0, BarrierTypes.DOWN_AND_IN_PUT, 0.7 * S0, num_obs_per_year=10**9)
    put_value = put.value(START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL)
    assert_close_mc(value(product), DISCOUNT_CURVE.df(expiry_dt) - put_value / S0)


def test_knock_in_at_maturity_matches_digital_puts():
    # Loss (1 - S_T / S0) when S_T is below the barrier: a cash-or-nothing put
    # minus an asset-or-nothing put per unit of the initial price.
    product = note(coupon=0.0, autocall_barrier=np.inf, knock_in_barrier=0.7, knock_in_type=KnockInTypes.AT_MATURITY)
    expiry_dt = product.observation_dts[-1]
    cash = EquityDigitalOption(expiry_dt, 70.0, OptionTypes.EUROPEAN_PUT, DigitalOptionTypes.CASH_OR_NOTHING)
    asset = EquityDigitalOption(expiry_dt, 70.0, OptionTypes.EUROPEAN_PUT, DigitalOptionTypes.ASSET_OR_NOTHING)
    loss = cash.value(START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL) - asset.value(
        START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL
    ) / S0
    assert_close_mc(value(product), DISCOUNT_CURVE.df(expiry_dt) - loss)


def test_coupons_match_a_strip_of_digital_calls():
    product = note(coupon=0.01, autocall_barrier=np.inf, coupon_barrier=0.8)
    strip = sum(
        EquityDigitalOption(dt, 80.0, OptionTypes.EUROPEAN_CALL, DigitalOptionTypes.CASH_OR_NOTHING).value(
            START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL
        )
        for dt in product.observation_dts
    )
    expected = DISCOUNT_CURVE.df(product.observation_dts[-1]) + 0.01 * strip
    assert_close_mc(value(product), expected)


def forward(dt):
    """Forward price per unit of the initial price"""
    return DIVIDEND_CURVE.df(dt) / DISCOUNT_CURVE.df(dt)


def test_memory_pays_missed_coupons():
    # With almost no volatility the stock follows its forward, which rises. A
    # coupon barrier between the first two forwards misses the first coupon.
    tiny_vol = BlackScholes(1e-10)
    dts = note(coupon=0.0).observation_dts
    barrier = 0.5 * (forward(dts[0]) + forward(dts[1]))
    df = [DISCOUNT_CURVE.df(dt) for dt in dts]

    plain = value(note(coupon=0.01, autocall_barrier=np.inf, coupon_barrier=barrier), tiny_vol)
    memory = value(note(coupon=0.01, autocall_barrier=np.inf, coupon_barrier=barrier, memory=True), tiny_vol)

    assert plain.value == pytest.approx(df[-1] + 0.01 * sum(df[1:]), abs=1e-9)
    assert memory.value == pytest.approx(df[-1] + 0.01 * (2 * df[1] + sum(df[2:])), abs=1e-9)


def test_step_down_barrier_and_snowball_coupon():
    # Not callable on the first two dates, then a barrier the stock reaches on
    # the third: called there, with three coupons when they accumulate.
    tiny_vol = BlackScholes(1e-10)
    dts = note(coupon=0.0).observation_dts
    barriers = [np.inf, np.inf] + [forward(dts[2]) - 1e-6] * (len(dts) - 2)
    df3 = DISCOUNT_CURVE.df(dts[2])

    single = value(note(coupon=0.02, autocall_barrier=barriers), tiny_vol)
    snowball = value(note(coupon=0.02, autocall_barrier=barriers, memory=True), tiny_vol)

    assert single.value == pytest.approx(1.02 * df3, abs=1e-9)
    assert snowball.value == pytest.approx(1.06 * df3, abs=1e-9)


def test_phoenix_lies_between_bond_and_par_and_is_reproducible():
    product = note(coupon=0.02, autocall_barrier=1.0, coupon_barrier=0.7, memory=True, knock_in_barrier=0.6)
    result = value(product)
    assert 0.8 < result.value < 1.1
    assert result.std_err < 2e-3
    assert value(product) == result
    assert product.value(START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL) == result.value


def test_bad_inputs_raise():
    with pytest.raises(FinError):
        note(coupon=0.01, autocall_barrier=[1.0, 1.0])
    with pytest.raises(FinError):
        note(coupon=0.01, knock_in_barrier=1.2)
    with pytest.raises(FinError):
        EquityAutocallable(MATURITY_DT, START_DT, FrequencyTypes.QUARTERLY, 0.01)
    product = note(coupon=0.01)
    with pytest.raises(FinError):
        product.value_mc(START_DT.add_days(1), S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL)
