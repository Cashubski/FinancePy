##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################

import numpy as np

from ...utils.math import normcdf
from ...utils.error import FinError
from ...models.bs_lookback_option import lookback_reflection_term
from ...models.gbm_process_simulator import get_paths_times
from ...products.fx.fx_option import FXOption
from ...utils.helpers import check_argument_types
from ...utils.date import Date
from ...utils.global_types import OptionTypes
from ...market.curves.discount_curve import DiscountCurve
from ...utils.helpers import option_years
from ...utils.check_values import check_curve_dt
from ...utils.valuation_log import log_value, log_table, log_row

##########################################################################
# TODO: Attempt control variate adjustment to monte carlo
# TODO: Sobol for Monte Carlo
# TODO: Vectorise the analytical pricing formula
##########################################################################


##########################################################################
# FLOAT STRIKE LOOKBACK CALL PAYS MAX(S(T)-s_min,0)
# FLOAT STRIKE LOOKBACK PUT PAYS MAX(s_max-S(T),0)
##########################################################################


class FXFloatLookbackOption(FXOption):
    """This is an FX option in which the strike of the option is not fixed
    but is set at expiry to equal the minimum fx rate in the case of a call
    or the maximum fx rate in the case of a put."""

    def __init__(self, expiry_dt: Date, opt_type: OptionTypes) -> None:
        """Create the FX Float Look Back Option by specifying the expiry
        date and the option type."""

        check_argument_types(self.__init__, locals())

        self.expiry_dt = expiry_dt
        self.opt_type = opt_type

    ##########################################################################

    def value(
        self,
        value_dt: Date,
        stock_price: float,
        domestic_curve: DiscountCurve,
        foreign_curve: DiscountCurve,
        volatility: float,
        stock_min_max: float,
    ):
        """Valuation of the Floating Lookback option using Black-Scholes
        using the formulae derived by Goldman, Sosin and Gatto (1979)."""

        t_exp = option_years(value_dt, self.expiry_dt)

        check_curve_dt(value_dt, domestic_curve)
        check_curve_dt(value_dt, foreign_curve)

        df = domestic_curve.df(self.expiry_dt)
        dq = foreign_curve.df(self.expiry_dt)

        r = domestic_curve.zero_rate_cc(self.expiry_dt)
        q = foreign_curve.zero_rate_cc(self.expiry_dt)

        v = volatility
        s0 = stock_price
        s_min = 0.0
        s_max = 0.0

        if self.opt_type == OptionTypes.EUROPEAN_CALL:
            s_min = stock_min_max
            if s_min > s0:
                raise FinError("s_min must be less than or equal to the stock price.")
        elif self.opt_type == OptionTypes.EUROPEAN_PUT:
            s_max = stock_min_max
            if s_max < s0:
                raise FinError("s_max must be greater than or equal to the stock price.")

        if v == 0.0 or t_exp == 0.0:
            terminal_spot = s0 * np.exp((r - q) * t_exp)
            if self.opt_type == OptionTypes.EUROPEAN_CALL:
                running_min = min(s_min, s0, terminal_spot)
                return df * max(terminal_spot - running_min, 0.0)
            if self.opt_type == OptionTypes.EUROPEAN_PUT:
                running_max = max(s_max, s0, terminal_spot)
                return df * max(running_max - terminal_spot, 0.0)
            raise FinError("Unknown lookback option type:" + str(self.opt_type))

        b = r - q

        # Taken from Haug Page 142
        if self.opt_type == OptionTypes.EUROPEAN_CALL:

            a1 = (np.log(s0 / s_min) + (b + (v**2) / 2.0) * t_exp) / v / np.sqrt(t_exp)
            a2 = a1 - v * np.sqrt(t_exp)
            term = lookback_reflection_term(np.log(s0 / s_min), a1, b, v, t_exp, -1.0)
            v = s0 * dq * normcdf(a1) - s_min * df * normcdf(a2) + s0 * df * term

        elif self.opt_type == OptionTypes.EUROPEAN_PUT:

            b1 = (np.log(s0 / s_max) + (b + (v**2) / 2.0) * t_exp) / v / np.sqrt(t_exp)
            b2 = b1 - v * np.sqrt(t_exp)
            term = lookback_reflection_term(np.log(s0 / s_max), b1, b, v, t_exp, 1.0)
            v = s_max * df * normcdf(-b2) - s0 * dq * normcdf(-b1) + s0 * df * term

        else:
            raise FinError("Unknown lookback option type:" + str(self.opt_type))

        return v

    ##########################################################################

    def value_mc(
        self,
        value_dt: Date,
        stock_price: float,
        domestic_curve: DiscountCurve,
        foreign_curve: DiscountCurve,
        volatility: float,
        stock_min_max,
        num_paths: int = 10000,
        num_steps_per_year: int = 252,
        seed=4242,
    ):
        """Value FX floating lookback option using Monte Carlo"""
        t_exp = option_years(value_dt, self.expiry_dt)

        check_curve_dt(value_dt, domestic_curve)
        check_curve_dt(value_dt, foreign_curve)

        r = domestic_curve.zero_rate_cc(self.expiry_dt)
        q = foreign_curve.zero_rate_cc(self.expiry_dt)

        df = domestic_curve.df(self.expiry_dt)

        mu = r - q

        opt_type = self.opt_type
        s_min = 0.0
        s_max = 0.0

        if self.opt_type == OptionTypes.EUROPEAN_CALL:
            s_min = stock_min_max
            if s_min > stock_price:
                raise FinError("s_min must be less than or equal to the stock price.")
        elif self.opt_type == OptionTypes.EUROPEAN_PUT:
            s_max = stock_min_max
            if s_max < stock_price:
                raise FinError("s_max must be greater than or equal to the stock price.")

        if t_exp < 0.0:
            raise FinError("Valuation date after expiry date.")
        if t_exp == 0.0:
            if opt_type == OptionTypes.EUROPEAN_CALL:
                return max(stock_price - s_min, 0.0)
            if opt_type == OptionTypes.EUROPEAN_PUT:
                return max(s_max - stock_price, 0.0)

        num_time_steps = max(1, int(t_exp * num_steps_per_year))

        t_all, s_all = get_paths_times(num_paths, num_time_steps, t_exp, mu, stock_price, volatility, seed)

        # Due to anti-thetics we have doubled the number of paths
        num_paths = 2 * num_paths
        payoff = np.zeros(num_paths)

        if opt_type == OptionTypes.EUROPEAN_CALL:
            # minimum on time dimension axis 1
            s_minormcdf_vector = np.min(s_all, axis=1)
            s_minormcdf_vector = np.minimum(s_minormcdf_vector, s_min)
            payoff = np.maximum(s_all[:, -1] - s_minormcdf_vector, 0.0)
        elif opt_type == OptionTypes.EUROPEAN_PUT:
            # maximum on time dimension axis 1
            s_max_vector = np.max(s_all, axis=1)
            s_max_vector = np.maximum(s_max_vector, s_max)
            payoff = np.maximum(s_max_vector - s_all[:, -1], 0.0)
        else:
            raise FinError("Unknown lookback option type:" + str(opt_type))

        v = payoff.mean() * df
        return v


##########################################################################
