import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.models.bs_lookback_option import W_EXPANSION_LIMIT, lookback_reflection_term
from financepy.products.equity.equity_fixed_lookback_option import EquityFixedLookbackOption
from financepy.products.equity.equity_float_lookback_option import EquityFloatLookbackOption
from financepy.products.fx.fx_fixed_lookback_option import FXFixedLookbackOption
from financepy.products.fx.fx_float_lookback_option import FXFloatLookbackOption
from financepy.utils.date import Date
from financepy.utils.global_types import OptionTypes

# The lookback formulas divide by w = 2(r - q) / vol^2, so they need care when r - q is zero or
# close to it. Reference values are the same formulas evaluated with 60-digit arithmetic, taking
# the r = q value as their limit. They agree with QuantLib's AnalyticContinuousFixedLookbackEngine
# and AnalyticContinuousFloatingLookbackEngine to 1e-6 at r - q = 1e-4 and 1e-7, and at r - q =
# +-1e-9 for the two equal-rate cases.

VALUE_DT = Date(1, 1, 2025)
EXPIRY_DT = Date(1, 7, 2025)
STOCK_PRICE = 100.0
VOLATILITY = 0.25

# (r, q): equal rates, zero rates, and rates 1e-7 and 1e-4 apart
RATES = [(0.03, 0.03), (0.0, 0.0), (0.03, 0.03 - 1.0e-7), (0.03, 0.0299)]

# (option type, strike, running extreme, reference value for each entry of RATES)
FIXED_CASES = [
    (OptionTypes.EUROPEAN_CALL, 105.0, 100.0, [10.292803, 10.447070, 10.292805, 10.295435]),
    (OptionTypes.EUROPEAN_CALL, 95.0, 103.0, [19.765695, 20.061942, 19.765698, 19.768433]),
    (OptionTypes.EUROPEAN_PUT, 95.0, 100.0, [8.679538, 8.809627, 8.679536, 8.677582]),
    (OptionTypes.EUROPEAN_PUT, 100.0, 97.0, [13.276425, 13.475411, 13.276423, 13.274368]),
]

# (option type, running extreme, reference value for each entry of RATES)
FLOAT_CASES = [
    (OptionTypes.EUROPEAN_CALL, 95.0, [13.605705, 13.809627, 13.605708, 13.608634]),
    (OptionTypes.EUROPEAN_PUT, 110.0, [16.903947, 17.157302, 16.903944, 16.901303]),
]

FIXED_PARAMS = [(*case[:3], r, q, case[3][i]) for case in FIXED_CASES for i, (r, q) in enumerate(RATES)]
FLOAT_PARAMS = [(*case[:2], r, q, case[2][i]) for case in FLOAT_CASES for i, (r, q) in enumerate(RATES)]

# FinancePy's normcdf approximation alone moves these prices by up to about 1.2e-5
TOLERANCE = 2.0e-5


@pytest.mark.parametrize("opt_type, strike, extreme, r, q, expected", FIXED_PARAMS)
def test_equity_fixed_lookback_with_equal_rates(opt_type, strike, extreme, r, q, expected):
    option = EquityFixedLookbackOption(EXPIRY_DT, opt_type, strike)
    discount = FlatDiscountCurve(VALUE_DT, r)
    dividend = FlatDiscountCurve(VALUE_DT, q)

    price = option.value(VALUE_DT, STOCK_PRICE, discount, dividend, BlackScholes(VOLATILITY), extreme)

    assert price == pytest.approx(expected, abs=TOLERANCE)


@pytest.mark.parametrize("opt_type, strike, extreme, r, q, expected", FIXED_PARAMS)
def test_fx_fixed_lookback_with_equal_rates(opt_type, strike, extreme, r, q, expected):
    option = FXFixedLookbackOption(EXPIRY_DT, opt_type, strike)
    domestic = FlatDiscountCurve(VALUE_DT, r)
    foreign = FlatDiscountCurve(VALUE_DT, q)

    price = option.value(VALUE_DT, STOCK_PRICE, domestic, foreign, VOLATILITY, extreme)

    assert price == pytest.approx(expected, abs=TOLERANCE)


@pytest.mark.parametrize("opt_type, extreme, r, q, expected", FLOAT_PARAMS)
def test_equity_floating_lookback_with_equal_rates(opt_type, extreme, r, q, expected):
    option = EquityFloatLookbackOption(EXPIRY_DT, opt_type)
    discount = FlatDiscountCurve(VALUE_DT, r)
    dividend = FlatDiscountCurve(VALUE_DT, q)

    price = option.value(VALUE_DT, STOCK_PRICE, discount, dividend, BlackScholes(VOLATILITY), extreme)

    assert price == pytest.approx(expected, abs=TOLERANCE)


@pytest.mark.parametrize("opt_type, extreme, r, q, expected", FLOAT_PARAMS)
def test_fx_floating_lookback_with_equal_rates(opt_type, extreme, r, q, expected):
    option = FXFloatLookbackOption(EXPIRY_DT, opt_type)
    domestic = FlatDiscountCurve(VALUE_DT, r)
    foreign = FlatDiscountCurve(VALUE_DT, q)

    price = option.value(VALUE_DT, STOCK_PRICE, domestic, foreign, VOLATILITY, extreme)

    assert price == pytest.approx(expected, abs=TOLERANCE)


# Floating calls: the running minimum equal to the spot with r = q, and a large carry-to-variance
# ratio where the reflection term is a weight of about e^48 times a probability far in the tail.
# (expiry, spot, running minimum, r, q, vol, reference value)
FLOAT_CALL_CASES = [
    (Date(1, 7, 2025), 100.0, 100.0, 0.03, 0.03, 1.0, 44.279504),
    (Date(23, 7, 2029), 96.2, 79.49, 0.01, 0.06, 0.02, 0.564236),
]


@pytest.mark.parametrize("expiry_dt, spot, smin, r, q, vol, expected", FLOAT_CALL_CASES)
def test_floating_lookback_call_reflection_term(expiry_dt, spot, smin, r, q, vol, expected):
    first = FlatDiscountCurve(VALUE_DT, r)
    second = FlatDiscountCurve(VALUE_DT, q)

    equity = EquityFloatLookbackOption(expiry_dt, OptionTypes.EUROPEAN_CALL)
    fx = FXFloatLookbackOption(expiry_dt, OptionTypes.EUROPEAN_CALL)

    equity_price = equity.value(VALUE_DT, spot, first, second, BlackScholes(vol), smin)
    fx_price = fx.value(VALUE_DT, spot, first, second, vol, smin)

    assert equity_price == pytest.approx(expected, abs=TOLERANCE)
    assert fx_price == pytest.approx(expected, abs=TOLERANCE)


@pytest.mark.parametrize("phi", [1.0, -1.0])
def test_lookback_reflection_term_is_continuous_at_the_expansion_limit(phi):
    # Here the first order term of the expansion is about 1e-7, so dropping it would fail
    vol, t, log_s_over_x = 1.0, 2.0, -0.05 * phi
    b_limit = W_EXPANSION_LIMIT * vol * vol / 2.0

    values = []
    for b in (0.999 * b_limit, 1.001 * b_limit):
        d = (log_s_over_x + (b + vol * vol / 2.0) * t) / (vol * t**0.5)
        values.append(lookback_reflection_term(log_s_over_x, d, b, vol, t, phi))

    assert values[0] == pytest.approx(values[1], abs=1.0e-8)
