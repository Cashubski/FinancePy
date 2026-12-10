"""The three vol surfaces build with SolverTypes.NELDER_MEAD_NUMBA and reprice their quotes."""

import numpy as np

from financepy.utils.date import Date
from financepy.utils.global_types import FXATMMethodTypes
from financepy.utils.global_types import FXDeltaMethodTypes
from financepy.utils.global_types import SolverTypes
from financepy.utils.global_types import VolFuncTypes
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.volatility.equity_vol_surface import EquityVolSurface
from financepy.market.volatility.fx_vol_surface_plus import FXVolSurfacePlus
from financepy.market.volatility.swaption_vol_surface import SwaptionVolSurface

NUMBA = SolverTypes.NELDER_MEAD_NUMBA
SCIPY = SolverTypes.NELDER_MEAD
FALLBACK_MESSAGE = "Failed to converge, will try CG"


def _fx_surface(fin_solver_type):
    # EURUSD example from Clark, Tables 3.3 and 3.4, as in test_FinFXVolSurfacePlus
    value_dt = Date(10, 4, 2020)
    domestic_curve = FlatDiscountCurve(value_dt, 0.02940)
    foreign_curve = FlatDiscountCurve(value_dt, 0.03460)
    tenors = ["1M", "2M", "3M", "6M", "1Y", "2Y"]
    atm_vols = np.array([21.00, 21.00, 20.750, 19.400, 18.250, 17.677])
    ms_25d_vols = np.array([0.65, 0.75, 0.85, 0.90, 0.95, 0.85])
    rr_25d_vols = np.array([-0.20, -0.25, -0.30, -0.50, -0.60, -0.562])
    ms_10d_vols = np.array([2.433, 2.83, 3.228, 3.485, 3.806, 3.208])
    rr_10d_vols = np.array([-1.258, -1.297, -1.332, -1.408, -1.359, -1.208])

    return FXVolSurfacePlus(
        value_dt,
        1.3465,
        "EURUSD",
        "EUR",
        domestic_curve,
        foreign_curve,
        tenors,
        atm_vols,
        ms_25d_vols,
        rr_25d_vols,
        ms_10d_vols,
        rr_10d_vols,
        0.5,
        FXATMMethodTypes.FWD_DELTA_NEUTRAL,
        FXDeltaMethodTypes.SPOT_DELTA,
        VolFuncTypes.CLARK5,
        fin_solver_type=fin_solver_type,
    )


def _equity_surface(fin_solver_type):
    # Same grid as test_FinEquityVolSurface
    value_dt = Date(11, 1, 2021)
    expiry_dts = [
        Date(11, 2, 2021),
        Date(11, 3, 2021),
        Date(11, 4, 2021),
        Date(11, 7, 2021),
        Date(11, 10, 2021),
        Date(11, 1, 2022),
        Date(11, 1, 2023),
    ]
    strikes = np.array([3037, 3418, 3608, 3703, 3798, 3893, 3988, 4178, 4557])
    vol_grid = np.array(
        [
            [42.94, 31.30, 25.88, 22.94, 19.72, 16.90, 15.31, 17.54, 25.67],
            [37.01, 28.25, 24.19, 21.93, 19.57, 17.45, 15.89, 15.34, 21.15],
            [34.68, 27.38, 23.82, 21.85, 19.83, 17.98, 16.52, 15.31, 18.94],
            [31.41, 26.25, 23.51, 22.05, 20.61, 19.25, 18.03, 16.01, 15.90],
            [29.91, 25.58, 23.21, 22.01, 20.83, 19.70, 18.62, 16.63, 14.94],
            [29.26, 25.24, 23.03, 21.91, 20.81, 19.73, 18.69, 16.76, 14.63],
            [27.59, 24.33, 22.72, 21.93, 21.17, 20.43, 19.71, 18.36, 16.26],
        ]
    ) / 100.0
    discount_curve = FlatDiscountCurve(value_dt, 0.020)
    dividend_curve = FlatDiscountCurve(value_dt, 0.010)

    surface = EquityVolSurface(
        value_dt,
        3800.0,
        discount_curve,
        dividend_curve,
        expiry_dts,
        strikes,
        vol_grid,
        VolFuncTypes.SVI,
        fin_solver_type=fin_solver_type,
    )
    return surface, expiry_dts, strikes, vol_grid


def _swaption_surface(fin_solver_type):
    # Same grid as test_FinSwaptionVolSurface
    value_dt = Date(1, 1, 2026)
    expiry_dts = [value_dt.add_years(y) for y in (1, 2, 5)]
    fwd_swap_rates = np.array([0.030, 0.032, 0.035])
    offsets = np.array([-0.010, -0.005, 0.0, 0.005, 0.010])
    strike_grid = offsets[:, None] + fwd_swap_rates[None, :]
    vol_grid = np.array(
        [
            [0.300, 0.290, 0.280],
            [0.270, 0.265, 0.260],
            [0.250, 0.245, 0.240],
            [0.260, 0.255, 0.250],
            [0.280, 0.275, 0.270],
        ]
    )

    surface = SwaptionVolSurface(
        value_dt,
        expiry_dts,
        fwd_swap_rates,
        strike_grid,
        vol_grid,
        VolFuncTypes.SABR_BETA_HALF,
        fin_solver_type=fin_solver_type,
    )
    return surface, expiry_dts, strike_grid, vol_grid


def test_fx_vol_surface_plus_builds_with_numba_nelder_mead(capsys):
    """Before the fix the solver's result tuple was passed to the objective and numba raised a
    TypingError, which is not a FinError, so the CG fallback never ran."""
    numba_surface = _fx_surface(NUMBA)
    assert FALLBACK_MESSAGE not in capsys.readouterr().out

    numba_surface.check_calibration(False, tol=1e-6)
    assert capsys.readouterr().out == ""

    # the fit to the five quotes per tenor is exact (objective below 1e-8 with tol 1e-8 on
    # the simplex), so both solvers must find the same parameters
    scipy_surface = _fx_surface(SCIPY)
    np.testing.assert_allclose(numba_surface.parameters, scipy_surface.parameters, atol=1e-6)


def test_equity_vol_surface_builds_with_numba_nelder_mead(capsys):
    """Before the fix np.array() of the result tuple raised ValueError outside the fallback."""
    surface, expiry_dts, strikes, vol_grid = _equity_surface(NUMBA)
    assert FALLBACK_MESSAGE not in capsys.readouterr().out

    fitted = np.array(
        [[surface.vol_from_strike_dt(k, dt) for k in strikes] for dt in expiry_dts]
    )
    # SVI with five parameters does not fit nine strikes exactly: the worst error is 0.53 vol
    # points at the 1M 3418 strike, the same as the SciPy build; one vol point leaves room for
    # a different local minimum of similar quality on the later expiries
    assert np.max(np.abs(fitted - vol_grid)) < 0.01


def test_swaption_vol_surface_builds_with_numba_nelder_mead(capsys):
    """Before the fix np.array() of the result tuple raised ValueError outside the fallback."""
    numba_surface, expiry_dts, strike_grid, vol_grid = _swaption_surface(NUMBA)
    assert FALLBACK_MESSAGE not in capsys.readouterr().out

    scipy_surface = _swaption_surface(SCIPY)[0]
    for i, expiry_dt in enumerate(expiry_dts):
        for j in range(strike_grid.shape[0]):
            k = strike_grid[j][i]
            numba_vol = numba_surface.vol_from_strike_dt(k, expiry_dt)
            scipy_vol = scipy_surface.vol_from_strike_dt(k, expiry_dt)
            # both solvers stop at a coordinate tolerance of 1e-6 on the SABR parameters
            assert abs(numba_vol - scipy_vol) < 1e-5
            assert abs(numba_vol - vol_grid[j][i]) < 0.01

    assert numba_surface.check_calibration(False) < 0.01
