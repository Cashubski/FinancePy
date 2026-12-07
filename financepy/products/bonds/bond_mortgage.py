##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################

from enum import Enum
from math import exp, expm1, isfinite, log1p
from collections.abc import Sequence

import numpy as np
import pandas as pd

from ...utils.error import FinError
from ...utils.frequency import annual_frequency, FrequencyTypes
from ...utils.calendar import CalendarTypes
from ...utils.schedule import Schedule
from ...utils.calendar import BusDayAdjustTypes
from ...utils.calendar import DateGenRuleTypes
from ...utils.day_count import DayCountTypes
from ...utils.date import Date
from ...utils.helpers import label_to_string, check_argument_types
from ...utils.valuation_log import log_value

########################################################################################


class BondMortgageTypes(Enum):
    REPAYMENT = 1
    INTEREST_ONLY = 2


########################################################################################


class BondMortgage:
    """A mortgage is a vector of dates and flows generated in order to repay
    a fixed amount given a known interest rate. Payments are all the same
    amount but with a varying mixture of interest and repayment of principal.
    """

    def __init__(
        self,
        start_dt: Date,
        end_dt: Date,
        principal: float,
        freq_type: FrequencyTypes = FrequencyTypes.MONTHLY,
        accrual_dc_type: DayCountTypes = DayCountTypes.ACT_360,
        calendar_type: CalendarTypes = CalendarTypes.WEEKEND,
        bus_day_adjust_type: BusDayAdjustTypes = BusDayAdjustTypes.FOLLOWING,
        date_gen_rule_type: DateGenRuleTypes = DateGenRuleTypes.BACKWARD,
    ) -> None:
        """Create the mortgage using start and end dates and principal."""

        check_argument_types(self.__init__, locals())

        if start_dt > end_dt:
            raise FinError("Start Date after End Date")

        self.start_dt = start_dt
        self.end_dt = end_dt
        self.principal = principal
        self.freq_type = freq_type
        self.calendar_type = calendar_type
        self.bus_day_adjust_type = bus_day_adjust_type
        self.date_gen_rule_type = date_gen_rule_type
        self.accrual_dc_type = accrual_dc_type

        self.schedule = Schedule(
            start_dt,
            end_dt,
            self.freq_type,
            self.calendar_type,
            self.bus_day_adjust_type,
            self.date_gen_rule_type,
        )

        self.mortgage_type = None
        self.interest_flows = None
        self.principal_flows = None
        self.principal_remaining = None
        self.total_flows = None

    ###########################################################################

    def repayment_amount(self, zero_rate: float):
        """Determine monthly repayment amount based on current zero rate."""

        frequency = annual_frequency(self.freq_type)

        num_payments = len(self.schedule.adjusted_dts) - 1
        rate = zero_rate / frequency
        if rate == 0.0:
            return self.principal / num_payments
        if rate <= -1.0:
            raise FinError("Periodic mortgage rate must be greater than -1.")

        # Preserve the small rate and the small difference from one. Choose
        # the sign of the exponent to avoid unnecessary exponential overflow.
        exponent = num_payments * log1p(rate)
        if rate > 0.0:
            payment_factor = rate / -expm1(-exponent)
        else:
            payment_factor = rate * exp(exponent) / expm1(exponent)
        return self.principal * payment_factor

    ###########################################################################

    def generate_flows(
        self, zero_rate: float, mortgage_type: BondMortgageTypes
    ):
        """Generate the bond flow amounts."""

        self.mortgage_type = mortgage_type
        self.interest_flows = [0]
        self.principal_flows = [0]
        self.principal_remaining = [self.principal]
        self.total_flows = [0]

        num_flows = len(self.schedule.adjusted_dts)
        principal = self.principal
        frequency = annual_frequency(self.freq_type)

        if mortgage_type == BondMortgageTypes.REPAYMENT:
            monthly_flow = self.repayment_amount(zero_rate)
        elif mortgage_type == BondMortgageTypes.INTEREST_ONLY:
            monthly_flow = zero_rate * self.principal / frequency
        else:
            raise FinError("Unknown Mortgage type.")

        for _ in range(1, num_flows):
            interest_flow = principal * zero_rate / frequency
            principal_flow = monthly_flow - interest_flow
            principal = principal - principal_flow
            self.interest_flows.append(interest_flow)
            self.principal_flows.append(principal_flow)
            self.principal_remaining.append(principal)
            self.total_flows.append(monthly_flow)

    ###########################################################################

    def prepayment_schedule(
        self, zero_rate: float, cpr: float | Sequence[float]
    ) -> pd.DataFrame:
        """Project cash flows from a homogeneous pool of level-payment loans.

        Supply an annual conditional prepayment rate in [0, 1], either constant
        or one value per payment period. In each period, first collect contractual
        interest and scheduled principal, and then apply prepayments to the
        surviving balance. Each surviving loan keeps its original payment schedule.
        This is a pool projection, not a recast of a single loan.

        For monthly payments, single monthly mortality equals 1-(1-CPR)**(1/12)
        (SIFMA Uniform Practices, Standard Formulas, chapter SF, section B).
        Other payment frequencies use the corresponding periodic rate.
        The result has one row per payment date and does not change mortgage state.
        """
        dates = self.schedule.adjusted_dts[1:]
        n = len(dates)
        frequency = annual_frequency(self.freq_type)
        if self.freq_type in (FrequencyTypes.ZERO, FrequencyTypes.SIMPLE_INTEREST,
                              FrequencyTypes.CONTINUOUS):
            raise FinError("Pool projections require a regular payment frequency.")
        rate = zero_rate / frequency
        if n == 0 or not isfinite(rate) or rate <= -1:
            raise FinError("A nonempty schedule and a finite periodic rate > -1 are required.")
        if not isfinite(self.principal) or self.principal < 0:
            raise FinError("Pool principal must be finite and nonnegative.")
        speeds = np.asarray(cpr, dtype=float)
        if speeds.ndim == 0:
            speeds = np.full(n, speeds.item())
        if speeds.shape != (n,) or not np.all((0 <= speeds) & (speeds <= 1)):
            raise FinError("CPR must be in [0, 1], with one value per payment or a scalar.")

        balance = self.principal
        rows = []
        for i, (date, speed) in enumerate(zip(dates, speeds)):
            remaining = n - i
            interest = balance * rate
            # Scheduled principal fraction for a surviving loan with m payments
            # left: r / ((1+r)**m - 1). Avoid cancellation near zero and
            # overflow for large positive exponents.
            if remaining == 1:
                fraction = 1.0
            elif rate == 0:
                fraction = 1.0 / remaining
            else:
                x = remaining * log1p(rate)
                fraction = (-rate * exp(-x) / expm1(-x) if rate > 0
                            else rate / expm1(x))
            scheduled = balance * fraction
            balance -= scheduled
            mortality = 1.0 if speed == 1 else -expm1(log1p(-speed) / frequency)
            prepayment = balance * mortality
            balance -= prepayment
            rows.append((date, interest, scheduled, prepayment, balance,
                         interest + scheduled + prepayment))

        return pd.DataFrame(rows, columns=["payment_date", "interest", "scheduled_principal",
                                           "prepayment", "balance", "total_flow"])

    ###########################################################################

    def print_leg(self):
        print("START DATE:", self.start_dt)
        print("MATURITY DATE:", self.end_dt)
        print("MORTGAGE TYPE:", self.mortgage_type)
        print("FREQUENCY:", self.freq_type)
        print("DC_TYPE:", self.accrual_dc_type)
        print("CALENDAR:", self.calendar_type)
        print("BUS DAY RULE:", self.bus_day_adjust_type)
        print("DATE GEN RULE:", self.date_gen_rule_type)

        num_flows = len(self.schedule.adjusted_dts)

        print(
            "%15s %12s %12s %12s %12s"
            % ("PAYMENT DATE", "INTEREST", "PRINCIPAL", "OUTSTANDING", "TOTAL")
        )

        print("")
        for i in range(0, num_flows):
            print(
                "%15s %12.2f %12.2f %12.2f %12.2f"
                % (
                    self.schedule.adjusted_dts[i],
                    self.interest_flows[i],
                    self.principal_flows[i],
                    self.principal_remaining[i],
                    self.total_flows[i],
                )
            )

    ###########################################################################

    def __repr__(self):
        s = label_to_string("OBJECT TPE", type(self).__name__)
        s += label_to_string("START DATE", self.start_dt)
        s += label_to_string("MATURITY DATE", self.end_dt)
        s += label_to_string("MORTGAGE TYPE", self.mortgage_type)
        s += label_to_string("FREQUENCY", self.freq_type)
        s += label_to_string("DAY COUNT", self.accrual_dc_type)
        s += label_to_string("CALENDAR", self.calendar_type)
        s += label_to_string("BUS DAY_ADJUST", self.bus_day_adjust_type)
        s += label_to_string("DATE GEN RULE", self.date_gen_rule_type)
        return s

    ###########################################################################

    def _print(self):
        """Simple print function for backward compatibility."""
        print(self)


########################################################################################
