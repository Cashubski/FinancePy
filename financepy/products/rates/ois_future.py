##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

from typing import Union

import numpy as np

from ...utils.error import FinError
from ...utils.date import Date
from ...utils.calendar import Calendar, CalendarTypes, BusDayAdjustTypes
from ...utils.day_count import DayCount, DayCountTypes
from ...utils.helpers import label_to_string, check_argument_types
from ...market.curves.discount_curve import DiscountCurve
from ...utils.check_values import check_curve_dt
from .ibor_fra import IborFRA


class OISFuture:
    """Compounded overnight interest rate future (e.g. three-month SOFR).

    Prices are quoted as 100 minus the annualised futures rate in percent.
    Reference dates are supplied explicitly or as a start date and tenor.
    Only wholly forward reference periods are supported. The Ho-Lee model
    uses continuous compounding as an approximation to daily compounding,
    constant absolute short-rate volatility and ACT/365F model time.
    All rates and volatility are in decimal units; prices are in points.
    """

    def __init__(
        self,
        start_dt: Date,
        maturity_dt_or_tenor: Union[Date, str],
        accrual_dc_type: DayCountTypes = DayCountTypes.ACT_360,
        calendar_type: CalendarTypes = CalendarTypes.WEEKEND,
        bus_day_adjust_type: BusDayAdjustTypes = BusDayAdjustTypes.MODIFIED_FOLLOWING,
        futures_price: Union[float, None] = None,
        convexity: float = 0.0,
        name: str = "",
    ) -> None:
        check_argument_types(self.__init__, locals())

        if isinstance(maturity_dt_or_tenor, Date):
            maturity_dt = maturity_dt_or_tenor
        else:
            maturity_dt = Calendar(calendar_type).adjust(
                start_dt.add_tenor(maturity_dt_or_tenor), bus_day_adjust_type
            )

        if start_dt >= maturity_dt:
            raise FinError("Start date must be before maturity date")

        self.start_dt = start_dt
        self.maturity_dt = maturity_dt
        self.accrual_dc_type = accrual_dc_type
        self.calendar_type = calendar_type
        self.bus_day_adjust_type = bus_day_adjust_type
        self.name = name
        self.futures_price = futures_price
        self.convexity = convexity

        if futures_price is not None:
            self.futures_rate()

        if not np.isfinite(convexity):
            raise FinError("Convexity must be finite")

        self.accrual_factor = DayCount(accrual_dc_type).year_frac(
            start_dt, maturity_dt)[0]

        if not np.isfinite(self.accrual_factor) or self.accrual_factor <= 0.0:
            raise FinError("Invalid futures accrual factor")

    ##########################################################################

    def _check_value_dt(self, value_dt: Date):
        if value_dt > self.start_dt:
            raise FinError("Partially realised futures are not supported")

    ##########################################################################

    def _convexity_exponent(self, value_dt: Date, volatility: float):
        """Ho-Lee exponent for a compounded overnight futures rate."""
        self._check_value_dt(value_dt)
        if not np.isfinite(volatility) or volatility < 0.0:
            raise FinError("Volatility must be finite and non-negative")

        t1 = (self.start_dt - value_dt) / 365.0
        delta = (self.maturity_dt - self.start_dt) / 365.0

        return volatility**2 * delta * (
            0.5 * t1**2 + t1 * delta + delta**2 / 3.0
        )

    ##########################################################################

    def futures_rate(self) -> float:
        """Return the quoted futures rate in decimal units."""

        if self.futures_price is None:
            raise FinError("Futures price has not been specified")

        if not np.isfinite(self.futures_price):
            raise FinError("Invalid futures price")

        return (100.0 - self.futures_price) / 100.0

    ##########################################################################

    def fwd_rate(self) -> float:
        """Return the convexity-adjusted forward rate."""

        if not np.isfinite(self.convexity):
            raise FinError("Invalid convexity adjustment")

        rate = self.futures_rate() - self.convexity

        if 1.0 + self.accrual_factor * rate <= 0.0:
            raise FinError("Invalid forward compounding factor")

        return rate

    ##########################################################################

    def ho_lee_convexity(
        self,
        value_dt: Date,
        volatility: float,
    ) -> float:
        """Calculate the Ho-Lee convexity adjustment in decimal
        rate units for a wholly forward compounded OIS future.
        """

        self._check_value_dt(value_dt)

        if not np.isfinite(volatility) or volatility < 0.0:
            raise FinError("Invalid volatility")

        t1 = (self.start_dt - value_dt) / 365.0
        delta = (self.maturity_dt - self.start_dt) / 365.0

        alpha = self.accrual_factor
        rate = self.futures_rate()
        growth = 1.0 + alpha * rate

        if growth <= 0.0:
            raise FinError("Invalid compounding factor")

        exponent = volatility**2 * delta * (
            0.5 * t1**2 + t1 * delta + delta**2 / 3.0
        )

        return -growth * np.expm1(-exponent) / alpha

    ##########################################################################

    def fair_rate(self, ois_curve: DiscountCurve) -> float:
        """Return the forward compounded rate implied by the OIS curve."""
        self._check_value_dt(ois_curve.anchor_dt)
        df_start = ois_curve.df(self.start_dt)
        df_end = ois_curve.df(self.maturity_dt)
        return (df_start / df_end - 1.0) / self.accrual_factor

    ##########################################################################

    def fair_price(self, ois_curve: DiscountCurve) -> float:
        """Return the curve-implied futures price using the
        stored convexity adjustment."""

        rate = self.fair_rate(ois_curve) + self.convexity
        return 100.0 - 100.0 * rate

    ##########################################################################

    def maturity_df(self, ois_curve: DiscountCurve) -> float:
        """Return the implied maturity discount factor."""

        self._check_value_dt(ois_curve.anchor_dt)

        df_start = ois_curve.df(self.start_dt)

        return df_start / (
            1.0 + self.accrual_factor * self.fwd_rate()
        )

    ##########################################################################

    def __repr__(self):
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("NAME", self.name)
        s += label_to_string("REFERENCE START", self.start_dt)
        s += label_to_string("REFERENCE END", self.maturity_dt)
        s += label_to_string("FUTURES PRICE", self.futures_price)
        s += label_to_string("CONVEXITY (BP)", self.convexity * 10000.0)
        s += label_to_string("DAY COUNT", self.accrual_dc_type)
        s += label_to_string("BUS DAY RULE", self.bus_day_adjust_type)
        s += label_to_string("CALENDAR", self.calendar_type)
        return s

    def _print(self):
        print(self)
