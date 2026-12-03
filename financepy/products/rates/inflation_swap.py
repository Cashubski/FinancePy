##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

from enum import Enum
from typing import Union

from ...utils.error import FinError
from ...utils.date import Date
from ...utils.calendar import Calendar, CalendarTypes
from ...utils.calendar import BusDayAdjustTypes, DateGenRuleTypes
from ...utils.day_count import DayCount, DayCountTypes
from ...utils.frequency import FrequencyTypes
from ...utils.schedule import Schedule
from ...utils.global_vars import ONE_MILLION
from ...utils.global_types import SwapTypes
from ...utils.helpers import label_to_string, check_argument_types
from ...utils.check_values import check_curve_dt
from ...market.curves.discount_curve import DiscountCurve
from ...market.curves.inflation_index_curve import InflationIndexCurve

########################################################################################


class InflationSwapTypes(Enum):
    """Supported inflation swap payoff structures."""

    ZERO_COUPON = 1
    YEAR_ON_YEAR = 2


########################################################################################


class InflationSwap:
    """Class for managing inflation swaps: Zero-Coupon Inflation Swaps (ZCIS)
    and Year-on-Year Inflation Swaps (YYIS).

    In a Zero-Coupon Inflation Swap, a single fixed compounding payment
    N * ((1 + K)^T - 1) is exchanged at maturity for the cumulative realised
    inflation return N * (I(T_mat) / I(T_start) - 1).

    In a Year-on-Year Inflation Swap, periodic fixed coupons N * K * alpha_i
    are exchanged on each schedule date t_i for periodic inflation coupons
    N * (I(t_i) / I(t_{i-1}) - 1).

    Following FinancePy swap conventions, ``SwapTypes.PAY`` pays the fixed
    inflation rate and receives the floating inflation leg; ``SwapTypes.RECEIVE``
    receives the fixed rate and pays the inflation leg.
    """

    def __init__(
        self,
        effective_dt: Date,
        term_dt_or_tenor: Union[Date, str],
        fixed_leg_type: SwapTypes,
        fixed_rate: float,
        swap_type: InflationSwapTypes = InflationSwapTypes.ZERO_COUPON,
        freq_type: FrequencyTypes = FrequencyTypes.ANNUAL,
        dc_type: DayCountTypes = DayCountTypes.ACT_365F,
        notional: float = ONE_MILLION,
        calendar_type: CalendarTypes = CalendarTypes.WEEKEND,
        bus_day_adjust_type: BusDayAdjustTypes = BusDayAdjustTypes.MODIFIED_FOLLOWING,
        date_gen_rule_type: DateGenRuleTypes = DateGenRuleTypes.BACKWARD,
        end_of_month: bool = False,
    ) -> None:
        """Create an inflation swap contract."""

        check_argument_types(self.__init__, locals())

        if notional <= 0.0:
            raise FinError("Notional must be positive")

        if fixed_rate <= -1.0:
            raise FinError("Fixed rate must be greater than -1.0")

        if isinstance(term_dt_or_tenor, Date):
            termination_dt = term_dt_or_tenor
        else:
            termination_dt = effective_dt.add_tenor(term_dt_or_tenor)

        calendar = Calendar(calendar_type)
        maturity_dt = calendar.adjust(termination_dt, bus_day_adjust_type)

        if effective_dt >= maturity_dt:
            raise FinError("Effective date must be before maturity date")

        self.effective_dt = effective_dt
        self.termination_dt = termination_dt
        self.maturity_dt = maturity_dt
        self.fixed_leg_type = fixed_leg_type
        self.fixed_rate = fixed_rate
        self.swap_type = swap_type
        self.freq_type = freq_type
        self.dc_type = dc_type
        self.notional = notional
        self.calendar_type = calendar_type
        self.bus_day_adjust_type = bus_day_adjust_type
        self.date_gen_rule_type = date_gen_rule_type
        self.end_of_month = end_of_month

        if self.swap_type == InflationSwapTypes.ZERO_COUPON:
            self.payment_dts = [self.effective_dt, self.maturity_dt]
        else:
            schedule = Schedule(
                self.effective_dt,
                self.termination_dt,
                self.freq_type,
                self.calendar_type,
                self.bus_day_adjust_type,
                self.date_gen_rule_type,
                end_of_month=self.end_of_month,
            )
            self.payment_dts = schedule.adjusted_dts

    ###########################################################################

    def fixed_leg_value(
        self,
        value_dt: Date,
        discount_curve: DiscountCurve,
    ) -> float:
        """Present value of the fixed leg (unsigned, before pay/receive sign)."""

        check_curve_dt(value_dt, discount_curve)

        if value_dt >= self.maturity_dt:
            return 0.0

        day_counter = DayCount(self.dc_type)

        if self.swap_type == InflationSwapTypes.ZERO_COUPON:
            alpha = day_counter.year_frac(self.effective_dt, self.maturity_dt)[0]
            df = discount_curve.df(self.maturity_dt)
            return float(self.notional * ((1.0 + self.fixed_rate) ** alpha - 1.0) * df)

        pv = 0.0
        for i in range(1, len(self.payment_dts)):
            prev_dt = self.payment_dts[i - 1]
            pay_dt = self.payment_dts[i]
            if pay_dt > value_dt:
                alpha = day_counter.year_frac(prev_dt, pay_dt)[0]
                df = discount_curve.df(pay_dt)
                pv += self.notional * self.fixed_rate * alpha * df

        return float(pv)

    ###########################################################################

    def inflation_leg_value(
        self,
        value_dt: Date,
        discount_curve: DiscountCurve,
        inflation_curve: InflationIndexCurve,
    ) -> float:
        """Present value of the floating inflation leg (unsigned)."""

        check_curve_dt(value_dt, discount_curve)

        if value_dt >= self.maturity_dt:
            return 0.0

        if self.swap_type == InflationSwapTypes.ZERO_COUPON:
            cpi_start = inflation_curve.index_value(self.effective_dt)
            cpi_end = inflation_curve.index_value(self.maturity_dt)
            if cpi_start <= 0.0:
                raise FinError("Start CPI index value must be positive")
            df = discount_curve.df(self.maturity_dt)
            return float(self.notional * (cpi_end / cpi_start - 1.0) * df)

        pv = 0.0
        for i in range(1, len(self.payment_dts)):
            prev_dt = self.payment_dts[i - 1]
            pay_dt = self.payment_dts[i]
            if pay_dt > value_dt:
                cpi_prev = inflation_curve.index_value(prev_dt)
                cpi_curr = inflation_curve.index_value(pay_dt)
                if cpi_prev <= 0.0:
                    raise FinError("Period start CPI index value must be positive")
                df = discount_curve.df(pay_dt)
                pv += self.notional * (cpi_curr / cpi_prev - 1.0) * df

        return float(pv)

    ###########################################################################

    def value(
        self,
        value_dt: Date,
        discount_curve: DiscountCurve,
        inflation_curve: InflationIndexCurve,
    ) -> float:
        """Mark-to-market value of the inflation swap."""

        pv_fixed = self.fixed_leg_value(value_dt, discount_curve)
        pv_infl = self.inflation_leg_value(value_dt, discount_curve, inflation_curve)

        if self.fixed_leg_type == SwapTypes.PAY:
            return pv_infl - pv_fixed
        return pv_fixed - pv_infl

    ###########################################################################

    def pv01(
        self,
        value_dt: Date,
        discount_curve: DiscountCurve,
    ) -> float:
        """Present value of a 1-unit fixed-rate annuity (per unit notional)
        for Year-on-Year inflation swaps, or discounted accrual factor for ZCIS."""

        check_curve_dt(value_dt, discount_curve)

        if value_dt >= self.maturity_dt:
            raise FinError("No remaining cashflows after maturity date")

        day_counter = DayCount(self.dc_type)

        if self.swap_type == InflationSwapTypes.ZERO_COUPON:
            alpha = day_counter.year_frac(self.effective_dt, self.maturity_dt)[0]
            return float(alpha * discount_curve.df(self.maturity_dt))

        annuity = 0.0
        for i in range(1, len(self.payment_dts)):
            prev_dt = self.payment_dts[i - 1]
            pay_dt = self.payment_dts[i]
            if pay_dt > value_dt:
                alpha = day_counter.year_frac(prev_dt, pay_dt)[0]
                annuity += alpha * discount_curve.df(pay_dt)

        return float(annuity)

    ###########################################################################

    def fair_rate(
        self,
        value_dt: Date,
        discount_curve: DiscountCurve,
        inflation_curve: InflationIndexCurve,
    ) -> float:
        """Par fixed inflation rate that sets the swap value to zero."""

        check_curve_dt(value_dt, discount_curve)

        if value_dt >= self.maturity_dt:
            raise FinError("No remaining cashflows after maturity date")

        day_counter = DayCount(self.dc_type)

        if self.swap_type == InflationSwapTypes.ZERO_COUPON:
            cpi_start = inflation_curve.index_value(self.effective_dt)
            cpi_end = inflation_curve.index_value(self.maturity_dt)
            if cpi_start <= 0.0 or cpi_end <= 0.0:
                raise FinError("CPI index values must be positive")
            alpha = day_counter.year_frac(self.effective_dt, self.maturity_dt)[0]
            return float((cpi_end / cpi_start) ** (1.0 / alpha) - 1.0)

        pv_infl_unit = self.inflation_leg_value(
            value_dt, discount_curve, inflation_curve
        ) / self.notional
        annuity = self.pv01(value_dt, discount_curve)
        return float(pv_infl_unit / annuity)

    ###########################################################################

    def __repr__(self) -> str:
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("EFFECTIVE DATE", self.effective_dt)
        s += label_to_string("MATURITY DATE", self.maturity_dt)
        s += label_to_string("SWAP TYPE", self.swap_type)
        s += label_to_string("FIXED LEG TYPE", self.fixed_leg_type)
        s += label_to_string("FIXED RATE", self.fixed_rate)
        s += label_to_string("FREQUENCY", self.freq_type)
        s += label_to_string("DAY COUNT", self.dc_type)
        s += label_to_string("NOTIONAL", self.notional, "")
        return s

    ###########################################################################

    def _print(self) -> None:
        """Simple print function for backward compatibility."""
        print(self)


########################################################################################
