import numpy as np
import pytest
from pytest import approx

from financepy.utils.global_types import OptionTypes
from financepy.products.equity.equity_vanilla_option import EquityVanillaOption
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.utils.date import Date
from financepy.utils.global_vars import G_DAYS_IN_YEAR
from financepy.models.equity_crr_tree import crr_tree_val_avg
from financepy.models.bs_american_analytic import BlackScholesAlgorithmTypes
from financepy.models.bs_american_analytic import american_value
from financepy.models.bs_european_analytic import european_value

from financepy.models.finite_difference import black_scholes_fd, fn_dx, fn_dxx
from financepy.models.finite_difference import option_payoff
from financepy.models.finite_difference import solve_tridiagonal_matrix
from financepy.models.finite_difference import band_matrix_multiplication
from financepy.utils.math import transpose_tridiagonal_matrix

########################################################################################


def test_black_scholes_fd():
    """
    Compare the output of black_schole_finite_difference to kBlack::fdRunner from
    https://github.com/domokane/CompFin/blob/main/Week%204/xladdin/Utility/kBlack.cpp

    Results are identical to 3dp. The residual is due to differences interest and
    dividend rates determined from the discount and dividend curves.
    """
    s0 = 1
    r = 0.04
    dividend_yield = 0.07
    volatility = 0.2

    time_to_expiry = 5
    strike = 1.025
    dig = False
    smooth = False

    theta = 0.5
    wind = 0
    num_std = 5
    num_t = 50
    num_s = 200
    update = False

    opt_type_value = OptionTypes.EUROPEAN_CALL.value

    v = black_scholes_fd(
        spot_price=s0,
        volatility=volatility,
        time_to_expiry=time_to_expiry,
        strike_price=strike,
        risk_free_rate=r,
        dividend_yield=dividend_yield,
        digital=dig,
        opt_type_value=opt_type_value,
        smooth=smooth,
        theta=theta,
        wind=wind,
        num_std=num_std,
        num_steps_per_year=num_t,
        num_samples=num_s,
        update=update,
    )
    assert v == approx(0.07939664662902503, abs=1e-3)

    smooth = True
    v = black_scholes_fd(
        spot_price=s0,
        volatility=volatility,
        time_to_expiry=time_to_expiry,
        strike_price=strike,
        risk_free_rate=r,
        dividend_yield=dividend_yield,
        digital=dig,
        opt_type_value=opt_type_value,
        smooth=smooth,
        theta=theta,
        wind=wind,
        num_std=num_std,
        num_steps_per_year=num_t,
        num_samples=num_s,
        update=update,
    )
    assert v == approx(0.07945913698961202, abs=1e-3)
    smooth = 0

    dig = 1
    v = black_scholes_fd(
        spot_price=s0,
        volatility=volatility,
        time_to_expiry=time_to_expiry,
        strike_price=strike,
        risk_free_rate=r,
        dividend_yield=dividend_yield,
        digital=dig,
        opt_type_value=opt_type_value,
        smooth=smooth,
        theta=theta,
        wind=wind,
        num_std=num_std,
        num_steps_per_year=num_t,
        num_samples=num_s,
        update=update,
    )
    assert v == approx(0.2153451094307548, abs=1e-3)

    # smooth dig
    smooth = 1
    v = black_scholes_fd(
        spot_price=s0,
        volatility=volatility,
        time_to_expiry=time_to_expiry,
        strike_price=strike,
        risk_free_rate=r,
        dividend_yield=dividend_yield,
        digital=dig,
        opt_type_value=opt_type_value,
        smooth=smooth,
        theta=theta,
        wind=wind,
        num_std=num_std,
        num_steps_per_year=num_t,
        num_samples=num_s,
        update=update,
    )
    assert v == approx(0.22078914857802928, abs=1e-3)
    smooth = 0
    dig = 0

    opt_type_value = OptionTypes.EUROPEAN_PUT.value

    v = black_scholes_fd(
        spot_price=s0,
        volatility=volatility,
        time_to_expiry=time_to_expiry,
        strike_price=strike,
        risk_free_rate=r,
        dividend_yield=dividend_yield,
        digital=dig,
        opt_type_value=opt_type_value,
        smooth=smooth,
        theta=theta,
        wind=wind,
        num_std=num_std,
        num_steps_per_year=num_t,
        num_samples=num_s,
        update=update,
    )
    assert v == approx(0.2139059947533305, abs=1e-3)

    opt_type_value = OptionTypes.AMERICAN_PUT.value

    v = black_scholes_fd(
        spot_price=s0,
        volatility=volatility,
        time_to_expiry=time_to_expiry,
        strike_price=strike,
        risk_free_rate=r,
        dividend_yield=dividend_yield,
        digital=dig,
        opt_type_value=opt_type_value,
        smooth=smooth,
        theta=theta,
        wind=wind,
        num_std=num_std,
        num_steps_per_year=num_t,
        num_samples=num_s,
        update=update,
    )
    assert v == approx(0.2165916613669189, abs=1e-3)

    opt_type_value = OptionTypes.AMERICAN_CALL.value

    v = black_scholes_fd(
        spot_price=s0,
        volatility=volatility,
        time_to_expiry=time_to_expiry,
        strike_price=strike,
        risk_free_rate=r,
        dividend_yield=dividend_yield,
        digital=dig,
        opt_type_value=opt_type_value,
        smooth=smooth,
        theta=theta,
        wind=wind,
        num_std=num_std,
        num_steps_per_year=num_t,
        num_samples=num_s,
        update=update,
    )
    assert v == approx(0.10259475990431438, abs=1e-3)

    opt_type_value = OptionTypes.EUROPEAN_CALL.value

    wind = 1
    v = black_scholes_fd(
        spot_price=s0,
        volatility=volatility,
        time_to_expiry=time_to_expiry,
        strike_price=strike,
        risk_free_rate=r,
        dividend_yield=dividend_yield,
        digital=dig,
        opt_type_value=opt_type_value,
        smooth=smooth,
        theta=theta,
        wind=wind,
        num_std=num_std,
        num_steps_per_year=num_t,
        num_samples=num_s,
        update=update,
    )
    assert v == approx(0.07834108133101789, abs=1e-3)

    wind = 2
    v = black_scholes_fd(
        spot_price=s0,
        volatility=volatility,
        time_to_expiry=time_to_expiry,
        strike_price=strike,
        risk_free_rate=r,
        dividend_yield=dividend_yield,
        digital=dig,
        opt_type_value=opt_type_value,
        smooth=smooth,
        theta=theta,
        wind=wind,
        num_std=num_std,
        num_steps_per_year=num_t,
        num_samples=num_s,
        update=update,
    )
    assert v == approx(0.08042112779963827, abs=1e-3)

    wind = -1
    v = black_scholes_fd(
        spot_price=s0,
        volatility=volatility,
        time_to_expiry=time_to_expiry,
        strike_price=strike,
        risk_free_rate=r,
        dividend_yield=dividend_yield,
        digital=dig,
        opt_type_value=opt_type_value,
        smooth=smooth,
        theta=theta,
        wind=wind,
        num_std=num_std,
        num_steps_per_year=num_t,
        num_samples=num_s,
        update=update,
    )
    assert v == approx(0.08042112779963827, abs=1e-3)
    wind = 0


########################################################################################


def test_european_call():
    """
    Check finite difference method gives similar result to binomial tree
    """
    spot_price = 50.0
    risk_free_rate = 0.06
    dividend_yield = 0.00
    volatility = 0.40

    value_dt = Date(1, 1, 2016)
    expiry_dt = Date(1, 1, 2021)
    time_to_expiry = (expiry_dt - value_dt) / G_DAYS_IN_YEAR
    num_steps_per_year = 100
    strike_price = 50.0
    opt_type_value = OptionTypes.EUROPEAN_CALL.value

    v = black_scholes_fd(
        spot_price=spot_price,
        volatility=volatility,
        time_to_expiry=time_to_expiry,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        digital=0,
        opt_type_value=opt_type_value,
        smooth=0,
        theta=0.5,
        wind=0,
        num_std=5,
        num_steps_per_year=num_steps_per_year,
        num_samples=1000,
        update=False,
    )
    value = crr_tree_val_avg(
        spot_price,
        risk_free_rate,  # continuously compounded
        dividend_yield,  # continuously compounded
        volatility,  # Black scholes volatility
        num_steps_per_year,
        time_to_expiry,
        opt_type_value,
        strike_price,
        True
    )
    assert v == approx(value["value"], abs=1e-2)


########################################################################################


def test_european_put():
    """
    Check finite difference method gives similar result to binomial tree
    """
    spot_price = 50.0
    risk_free_rate = 0.06
    dividend_yield = 0.00
    volatility = 0.40

    value_dt = Date(1, 1, 2016)
    expiry_dt = Date(1, 1, 2021)
    time_to_expiry = (expiry_dt - value_dt) / G_DAYS_IN_YEAR
    num_steps_per_year = 200
    strike_price = 50.0
    opt_type_value = OptionTypes.EUROPEAN_PUT.value

    v = black_scholes_fd(
        spot_price=spot_price,
        volatility=volatility,
        time_to_expiry=time_to_expiry,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        digital=0,
        opt_type_value=opt_type_value,
        smooth=0,
        theta=0.5,
        wind=0,
        num_std=5,
        num_steps_per_year=100,
        num_samples=1000,
        update=False,
    )
    value = crr_tree_val_avg(
        spot_price,
        risk_free_rate,  # continuously compounded
        dividend_yield,  # continuously compounded
        volatility,  # Black scholes volatility
        num_steps_per_year,
        time_to_expiry,
        opt_type_value,
        strike_price,
        True
    )
    assert v == approx(value["value"], abs=1e-2)


########################################################################################


def test_american_call():
    """
    Check finite difference method gives similar result to binomial tree
    """
    spot_price = 50.0
    risk_free_rate = 0.06
    dividend_yield = 0.05
    volatility = 0.40

    value_dt = Date(1, 1, 2016)
    expiry_dt = Date(1, 1, 2021)
    time_to_expiry = (expiry_dt - value_dt) / G_DAYS_IN_YEAR
    num_steps_per_year = 200
    strike_price = 50.0
    opt_type_value = OptionTypes.AMERICAN_CALL.value

    v = black_scholes_fd(
        spot_price=spot_price,
        volatility=volatility,
        time_to_expiry=time_to_expiry,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        digital=0,
        opt_type_value=opt_type_value,
        smooth=0,
        theta=0.5,
        wind=0,
        num_std=6,
        num_steps_per_year=100,
        num_samples=1000,
        update=False,
    )

    value = crr_tree_val_avg(
        spot_price,
        risk_free_rate,  # continuously compounded
        dividend_yield,  # continuously compounded
        volatility,  # Black scholes volatility
        num_steps_per_year,
        time_to_expiry,
        opt_type_value,
        strike_price,
        True
    )
    assert v == approx(value["value"], abs=1e-2)


########################################################################################


def test_american_put():
    """
    Check finite difference method gives similar result to binomial tree
    """
    spot_price = 50.0
    risk_free_rate = 0.06
    dividend_yield = 0.05
    volatility = 0.40

    value_dt = Date(1, 1, 2016)
    expiry_dt = Date(1, 1, 2021)
    time_to_expiry = (expiry_dt - value_dt) / G_DAYS_IN_YEAR
    num_steps_per_year = 100
    strike_price = 50.0
    opt_type_value = OptionTypes.AMERICAN_PUT.value

    v = black_scholes_fd(
        spot_price=spot_price,
        volatility=volatility,
        time_to_expiry=time_to_expiry,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        digital=0,
        opt_type_value=opt_type_value,
        smooth=0,
        theta=0.5,
        wind=0,
        num_std=5,
        num_steps_per_year=100,
        num_samples=10000,
        update=False,
    )
    value = crr_tree_val_avg(
        spot_price,
        risk_free_rate,  # continuously compounded
        dividend_yield,  # continuously compounded
        volatility,  # Black scholes volatility
        num_steps_per_year,
        time_to_expiry,
        opt_type_value,
        strike_price,
        True
    )
    assert v == approx(value["value"], abs=1e-2)


########################################################################################


def test_call_option():
    """
    Check finite difference method gives similar result to BlackScholes model
    """
    expiry_dt = Date(1, 7, 2015)
    strike_price = 100.0
    opt_type = OptionTypes.EUROPEAN_CALL
    call_option = EquityVanillaOption(expiry_dt, strike_price, opt_type)
    opt_type_value = opt_type.value

    value_dt = Date(1, 1, 2015)
    spot_price = 100
    volatility = 0.30
    risk_free_rate = 0.05
    dividend_yield = 0.01
    model = BlackScholes(volatility)
    time_to_expiry = (expiry_dt - value_dt) / G_DAYS_IN_YEAR
    discount_curve = FlatDiscountCurve(value_dt, risk_free_rate)
    dividend_curve = FlatDiscountCurve(value_dt, dividend_yield)

    # Call option
    v0 = call_option.value(value_dt, spot_price, discount_curve, dividend_curve, model)

    v = black_scholes_fd(
        spot_price=spot_price,
        volatility=volatility,
        time_to_expiry=time_to_expiry,
        strike_price=100.0,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        digital=0,
        opt_type_value=opt_type_value,
        smooth=0,
        theta=0.5,
        wind=0,
        num_std=5,
        num_steps_per_year=100,
        num_samples=1000,
        update=False,
    )
    assert v == approx(v0, 1e-2)


########################################################################################


def test_put_option():
    """
    Check finite difference method gives similar result to BlackScholes model
    """
    expiry_dt = Date(1, 7, 2015)
    strike_price = 100.0
    opt_type = OptionTypes.EUROPEAN_PUT
    put_option = EquityVanillaOption(expiry_dt, strike_price, opt_type)
    opt_type_value = opt_type.value

    value_dt = Date(1, 1, 2015)
    spot_price = 100
    volatility = 0.30
    risk_free_rate = 0.05
    dividend_yield = 0.1
    model = BlackScholes(volatility)
    time_to_expiry = (expiry_dt - value_dt) / G_DAYS_IN_YEAR
    discount_curve = FlatDiscountCurve(value_dt, risk_free_rate)
    dividend_curve = FlatDiscountCurve(value_dt, dividend_yield)

    # Call option
    v0 = put_option.value(value_dt, spot_price, discount_curve, dividend_curve, model)

    v = black_scholes_fd(
        spot_price=spot_price,
        volatility=volatility,
        time_to_expiry=time_to_expiry,
        strike_price=100.0,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        digital=0,
        opt_type_value=opt_type_value,
        smooth=0,
        theta=0.5,
        wind=0,
        num_std=5,
        num_steps_per_year=100,
        num_samples=1000,
        update=False,
    )

    assert v == approx(v0, 1e-2)


########################################################################################


@pytest.mark.parametrize("r, q", [(-0.01, 0.02), (0.03, -0.02), (-0.02, -0.01)])
@pytest.mark.parametrize("opt_type", [OptionTypes.EUROPEAN_CALL, OptionTypes.EUROPEAN_PUT])
def test_european_fd_negative_rate_or_dividend(r, q, opt_type):
    """Negative rates and dividend yields are valid inputs (e.g. EUR, CHF, JPY)."""
    s, t, k, vol = 100.0, 1.5, 95.0, 0.25

    v = black_scholes_fd(s, vol, t, k, r, q, opt_type.value)

    assert v == approx(american_value(s, t, k, r, q, vol, opt_type), abs=1e-3)


########################################################################################


def test_american_put_fd_negative_rate_no_early_exercise():
    """With r <= 0 and q >= 0 early exercise of a put is never optimal, so it is worth
    the European put."""
    s, t, k, r, q, vol = 80.0, 2.0, 100.0, -0.01, 0.02, 0.3

    v = black_scholes_fd(s, vol, t, k, r, q, OptionTypes.AMERICAN_PUT.value)

    assert v == approx(american_value(s, t, k, r, q, vol, OptionTypes.EUROPEAN_PUT), abs=1e-3)


########################################################################################


def test_american_call_fd_negative_rate():
    """With r < 0 < q the call can have two exercise boundaries, which the analytic
    approximations do not handle. Compare with a fine Leisen-Reimer tree."""
    s, t, k, r, q, vol = 130.0, 3.0, 100.0, -0.03, 0.03, 0.4

    v = black_scholes_fd(s, vol, t, k, r, q, OptionTypes.AMERICAN_CALL.value)
    v_lr = american_value(
        s, t, k, r, q, vol, OptionTypes.AMERICAN_CALL, BlackScholesAlgorithmTypes.LEISEN_REIMER, num_steps=2001
    )

    assert v == approx(v_lr, abs=2e-2)
    assert v >= american_value(s, t, k, r, q, vol, OptionTypes.EUROPEAN_CALL)


########################################################################################


# def test_dx():

#     np.testing.assert_array_equal(
#         fn_dx([0, 1, 2, 3, 4, 5], wind=0),
#         np.array(
#             [
#                 [0.0, -1.0, 1.0],
#                 [-0.5, 0.0, 0.5],
#                 [-0.5, 0.0, 0.5],
#                 [-0.5, 0.0, 0.5],
#                 [-0.5, 0.0, 0.5],
#                 [-1.0, 1.0, 0.0],
#             ]
#         ),
#     )
#     np.testing.assert_array_almost_equal(
#         fn_dx([0, 1, 1.5, 3, 5, 10], wind=0),
#         np.array(
#             [
#                 [0.0, -1, 1.0],
#                 [-0.33333333, -1.0, 1.33333333],
#                 [-1.5, 1.33333333, 0.16666667],
#                 [-0.38095238, 0.16666667, 0.21428571],
#                 [-0.35714286, 0.3, 0.05714286],
#                 [-0.2, 0.2, 0.0],
#             ]
#         ),
#         decimal=3,
#     )


# ########################################################################################


# def test_dxx():

#     np.testing.assert_array_equal(
#         fn_dxx([1, 1.5, 2, 2.5, 3]),
#         np.array(
#             [
#                 [0.0, 0.0, 0.0],
#                 [4.0, -8.0, 4.0],
#                 [4.0, -8.0, 4.0],
#                 [4.0, -8.0, 4.0],
#                 [0.0, 0.0, 0.0],
#             ]
#         ),
#     )


########################################################################################


def test_solve_tridiagonal_matrix():

    m = np.array([[0, 1, 1, 1], [-2, -2, -2, -2], [1, 1, 1, 0]]).T

    r = np.array([1, 1, 1, 1]) * 0.04
    u = solve_tridiagonal_matrix(m, r)

    np.testing.assert_array_equal(u, np.array([-0.08, -0.12, -0.12, -0.08]))


########################################################################################


def test_band_matrix_multiplication():

    m = np.array([[0, 1, 1, 1], [-2, -2, -2, -2], [1, 1, 1, 0]]).T
    u = np.array([-0.08, -0.12, -0.12, -0.08])
    np.testing.assert_array_almost_equal(
        band_matrix_multiplication(m, 1, 1, u), np.array([0.04] * 4)
    )


########################################################################################


def _tridiagonal_to_dense(a_matrix):
    n = a_matrix.shape[0]
    dense = np.zeros((n, n))
    for i in range(n):
        if i > 0:
            dense[i, i - 1] = a_matrix[i, 0]
        dense[i, i] = a_matrix[i, 1]
        if i < n - 1:
            dense[i, i + 1] = a_matrix[i, 2]
    return dense


def test_transpose_tridiagonal_matrix():
    # Non-symmetric matrix: the sub- and super-diagonals must also shift by a row
    m = np.array([[0.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 0.0]])

    mt = transpose_tridiagonal_matrix(m)

    np.testing.assert_array_equal(_tridiagonal_to_dense(mt), _tridiagonal_to_dense(m).T)


########################################################################################


def test_odd_num_samples_values_at_spot():
    """The value is read at the middle grid node, which is only the spot when the number
    of intervals is even. An odd num_samples used to return the value half a step above
    the spot: 13.197 against 13.020 for 501 intervals."""
    s, t, k, r, q, vol = 100.0, 1.0, 100.0, 0.05, 0.02, 0.3
    opt_type_value = OptionTypes.EUROPEAN_CALL.value

    bs = european_value(s, t, k, r, q, vol, opt_type_value)

    for num_samples in (500, 501):
        v = black_scholes_fd(
            s, vol, t, k, r, q, opt_type_value, num_steps_per_year=400, num_samples=num_samples
        )
        # 500 intervals are 6.5e-4 below Black-Scholes
        assert v == approx(bs, abs=1e-3)


########################################################################################


def test_odd_num_samples_american_put_dispatcher():
    """Through american_value an odd num_samples agrees with the even grid next to it.
    It used to be 10.408 against 10.470."""
    s, t, k, r, q, vol = 100.0, 1.0, 100.0, 0.05, 0.02, 0.3
    opt_type = OptionTypes.AMERICAN_PUT
    algo_type = BlackScholesAlgorithmTypes.FINITE_DIFFERENCE

    v_even = american_value(s, t, k, r, q, vol, opt_type, algo_type, num_samples=1000)
    v_odd = american_value(s, t, k, r, q, vol, opt_type, algo_type, num_samples=1001)

    # 1000 and 1002 intervals differ by 2.3e-6
    assert v_odd == approx(v_even, abs=1e-4)


########################################################################################


def test_smooth_payoff_cell_averages():
    """With smooth=True each interior node carries the payoff averaged over its cell and
    the two end nodes, which have no cell, carry the exact payoff. The top node used to
    be 1.0 for the call and 1.0 - (s - k) for the put, and the put was not a cell average
    so it was positive above the strike."""
    k = 100.0
    s = np.exp(np.linspace(np.log(50.0), np.log(200.0), 9))
    sl = 0.5 * (np.roll(s, 1) + s)
    su = 0.5 * (s + np.roll(s, -1))

    call = option_payoff(s, k, True, False, OptionTypes.EUROPEAN_CALL.value)[0]
    put = option_payoff(s, k, True, False, OptionTypes.EUROPEAN_PUT.value)[0]

    assert call[0] == approx(0.0, abs=1e-12)
    assert call[-1] == approx(s[-1] - k, abs=1e-12)
    assert put[0] == approx(k - s[0], abs=1e-12)
    assert put[-1] == approx(0.0, abs=1e-12)

    for i in range(1, len(s) - 1):
        # The trapezium rule is exact for the kinked payoff once the strike is a node
        x = np.unique(np.append(np.linspace(sl[i], su[i], 11), np.clip(k, sl[i], su[i])))
        for payoff, f in ((call, np.maximum(x - k, 0.0)), (put, np.maximum(k - x, 0.0))):
            cell_avg = np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(x)) / (su[i] - sl[i])
            assert payoff[i] == approx(cell_avg, abs=1e-9)

    assert np.all(np.abs(put[1:-1][sl[1:-1] >= k]) < 1e-12)


########################################################################################


@pytest.mark.parametrize("num_std", [2.0, 3.0])
@pytest.mark.parametrize("opt_type", [OptionTypes.EUROPEAN_CALL, OptionTypes.EUROPEAN_PUT])
def test_smooth_payoff_matches_unsmoothed(num_std, opt_type):
    """Smoothing the payoff must not move the price by more than the discretisation
    error. With the wrong end nodes the smoothed call was 9.58 at num_std=2 and 12.68 at
    num_std=3 against 13.02 unsmoothed."""
    s, t, k, r, q, vol = 100.0, 1.0, 100.0, 0.05, 0.02, 0.3
    kwargs = dict(num_steps_per_year=400, num_samples=1000, num_std=num_std)

    bs = european_value(s, t, k, r, q, vol, opt_type.value)
    v_raw = black_scholes_fd(s, vol, t, k, r, q, opt_type.value, smooth=False, **kwargs)
    v_smooth = black_scholes_fd(s, vol, t, k, r, q, opt_type.value, smooth=True, **kwargs)

    # The unsmoothed grid is 4.8e-4 below Black-Scholes at num_std=2 and 6e-5 at 3,
    # and smoothing moves it by at most 1e-4
    assert v_raw == approx(bs, abs=1e-3)
    assert v_smooth == approx(bs, abs=1e-3)
    assert v_smooth == approx(v_raw, abs=2.5e-4)
