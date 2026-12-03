##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

from typing import Union

import numpy as np

from ...utils.error import FinError
from ...utils.date import Date
from ...utils.global_vars import ONE_MILLION, G_DAYS_IN_YEAR
from ...utils.helpers import label_to_string, check_argument_types
from ...market.curves.discount_curve import DiscountCurve

from .equity_variance_swap import EquityVarianceSwap

########################################################################################


class EquityVolatilitySwap:
    """Class for managing an equity volatility swap contract.

    A volatility swap exchanges realised annualised volatility over
    [start_dt, maturity_dt] against a fixed strike volatility. Because
    volatility is a concave function of variance (sqrt(V_T)), the fair
    volatility strike is strictly less than the square root of the fair
    variance strike whenever volatility is stochastic (Jensen's inequality).
    """

    def __init__(
        self,
        start_dt: Date,
        maturity_dt_or_tenor: Union[Date, str],
        strike_volatility: float,
        notional: float = ONE_MILLION,
        pay_strike_flag: bool = True,
    ) -> None:
        """Create an equity volatility swap contract."""

        check_argument_types(self.__init__, locals())

        if strike_volatility < 0.0:
            raise FinError("Strike volatility must be non-negative")

        if isinstance(maturity_dt_or_tenor, Date):
            maturity_dt = maturity_dt_or_tenor
        else:
            maturity_dt = start_dt.add_tenor(maturity_dt_or_tenor)

        if start_dt >= maturity_dt:
            raise FinError("Start date after or same as maturity date")

        self.start_dt = start_dt
        self.maturity_dt = maturity_dt
        self.strike_volatility = strike_volatility
        self.notional = notional
        self.pay_strike_flag = pay_strike_flag

        # Underlying variance swap used for static replication
        self._var_swap = EquityVarianceSwap(
            start_dt,
            maturity_dt,
            strike_volatility * strike_volatility,
            notional,
            pay_strike_flag,
        )

        # Replication portfolio is stored for inspection via print_weights()
        self.num_put_options = 0
        self.num_call_options = 0
        self.put_wts = []
        self.put_strikes = []
        self.call_wts = []
        self.call_strikes = []

    ###########################################################################

    def value(
        self,
        value_dt: Date,
        realised_vol: float,
        fair_strike_vol: float,
        discount_curve: DiscountCurve,
    ) -> float:
        """Value the volatility swap from realised and remaining fair volatility.

        Expected total variance over [start_dt, maturity_dt] is aggregated in
        variance space (time-weighted average of realised variance and
        remaining fair variance) and converted back to volatility. Paying the
        strike receives the floating volatility payoff; receiving the strike
        reverses the net payoff.
        """

        if value_dt < self.start_dt or value_dt > self.maturity_dt:
            raise FinError("Valuation date must be within the volatility swap life")

        if realised_vol < 0.0 or fair_strike_vol < 0.0:
            raise FinError("Realised and fair strike volatilities must be non-negative")

        t1 = (value_dt - self.start_dt) / G_DAYS_IN_YEAR
        t2 = (self.maturity_dt - self.start_dt) / G_DAYS_IN_YEAR

        expected_variance = (t1 * (realised_vol**2) + (t2 - t1) * (fair_strike_vol**2)) / t2
        expected_volatility = float(np.sqrt(expected_variance))

        payoff = expected_volatility - self.strike_volatility
        if not self.pay_strike_flag:
            payoff = -payoff

        df = discount_curve.df(self.maturity_dt)
        v = payoff * self.notional * df
        return v

    ###########################################################################

    @staticmethod
    def convexity_adjustment_from_var_of_var(
        fair_variance: float,
        var_of_variance: float,
    ) -> float:
        """Second-order Taylor / Brockhaus-Long convexity adjustment.

        Approximates sqrt(E[V_T]) - E[sqrt(V_T)] ~= Var(V_T) / (8 * E[V_T]^(3/2)).
        """

        if fair_variance <= 0.0:
            raise FinError("Fair variance must be positive")
        if var_of_variance < 0.0:
            raise FinError("Variance of variance must be non-negative")

        return float(var_of_variance / (8.0 * (fair_variance**1.5)))

    ###########################################################################

    @staticmethod
    def fair_strike_from_variance(
        fair_variance: float,
        t_mat: float,
        vol_of_vol: float = 0.0,
    ) -> float:
        """Convert a fair variance strike into a fair volatility strike.

        Applies the second-order convexity adjustment assuming lognormal
        volatility dynamics with annualised vol-of-vol `vol_of_vol` (nu), where
        Var(V_bar) ~= (4/3) * nu^2 * T * K_var^2, yielding:
            K_vol ~= sqrt(K_var) * (1 - (1/6) * nu^2 * T).
        When vol_of_vol == 0.0, returns sqrt(K_var).
        """

        if fair_variance < 0.0:
            raise FinError("Fair variance must be non-negative")
        if t_mat < 0.0:
            raise FinError("Time to maturity must be non-negative")
        if vol_of_vol < 0.0:
            raise FinError("Volatility of volatility must be non-negative")

        if fair_variance == 0.0:
            return 0.0

        var_of_variance = (4.0 / 3.0) * (vol_of_vol**2) * t_mat * (fair_variance**2)
        adj = EquityVolatilitySwap.convexity_adjustment_from_var_of_var(
            fair_variance, var_of_variance
        )
        fair_vol = float(np.sqrt(fair_variance) - adj)
        if fair_vol < 0.0:
            raise FinError(
                "Convexity adjustment exceeds sqrt(fair_variance); "
                "second-order approximation breaks down for this vol_of_vol and maturity"
            )
        return fair_vol

    ###########################################################################

    def fair_strike_approx(
        self,
        value_dt: Date,
        fwd_stock_price: float,
        strikes: np.ndarray,
        volatilities: np.ndarray,
        vol_of_vol: float = 0.0,
    ) -> float:
        """Approximate the fair volatility strike from a linear skew curve
        (Demeterfi et al. 1999) with an optional vol-of-vol convexity adjustment."""

        fair_var = self._var_swap.fair_strike_approx(
            value_dt, fwd_stock_price, strikes, volatilities
        )
        t_mat = (self.maturity_dt - value_dt) / G_DAYS_IN_YEAR
        return self.fair_strike_from_variance(fair_var, t_mat, vol_of_vol)

    ###########################################################################

    def fair_strike(
        self,
        value_dt: Date,
        stock_price: float,
        dividend_curve: DiscountCurve,
        volatility_curve,
        num_call_options: int,
        num_put_options: int,
        strike_spacing: float,
        discount_curve: DiscountCurve,
        use_forward: bool = True,
        vol_of_vol: float = 0.0,
    ) -> float:
        """Calculate the fair volatility strike via static option replication of
        the underlying variance swap (Demeterfi et al. 1999) minus a convexity
        adjustment for stochastic volatility."""

        fair_var = self._var_swap.fair_strike(
            value_dt,
            stock_price,
            dividend_curve,
            volatility_curve,
            num_call_options,
            num_put_options,
            strike_spacing,
            discount_curve,
            use_forward,
        )

        # Mirror replication portfolio state on self
        self.num_put_options = self._var_swap.num_put_options
        self.num_call_options = self._var_swap.num_call_options
        self.put_wts = self._var_swap.put_wts
        self.put_strikes = self._var_swap.put_strikes
        self.call_wts = self._var_swap.call_wts
        self.call_strikes = self._var_swap.call_strikes

        t_mat = (self.maturity_dt - value_dt) / G_DAYS_IN_YEAR
        return self.fair_strike_from_variance(fair_var, t_mat, vol_of_vol)

    ###########################################################################

    def realised_volatility(self, close_prices, use_logs: bool = True) -> float:
        """Calculate annualised realised volatility from closing prices."""

        var = self._var_swap.realised_variance(close_prices, use_logs=use_logs)
        return float(np.sqrt(var))

    ###########################################################################

    def print_weights(self) -> None:
        """Print the list of puts and calls used to replicate the underlying
        variance swap hedge."""

        self._var_swap.print_weights()

    ###########################################################################

    def __repr__(self) -> str:
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("START DATE", self.start_dt)
        s += label_to_string("MATURITY DATE", self.maturity_dt)
        s += label_to_string("STRIKE VOLATILITY", self.strike_volatility)
        s += label_to_string("NOTIONAL", self.notional)
        s += label_to_string("PAY STRIKE FLAG", self.pay_strike_flag, "")
        return s

    ###########################################################################

    def _print(self) -> None:
        """Simple print function for backward compatibility."""
        print(self)


########################################################################################
