##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################

from typing import Union

import numpy as np

from ...utils.frequency import FrequencyTypes
from ...utils.error import FinError
from ...utils.global_types import KnockInTypes
from ...utils.helpers import label_to_string, check_argument_types
from ...utils.helpers import option_years
from ...utils.date import Date
from ...utils.calendar import BusDayAdjustTypes
from ...utils.calendar import CalendarTypes, DateGenRuleTypes
from ...utils.schedule import Schedule
from ...utils.check_values import check_curve_dt
from ...utils.stats import std_err
from ...utils.mc_result import MCResult
from ...products.equity.equity_option import EquityOption
from ...market.curves.discount_curve import DiscountCurve
from ...models.black_scholes import BlackScholes
from ...models.model import Model

########################################################################################


class EquityAutocallable(EquityOption):
    """An equity autocallable note on a single stock. On each observation date
    the note is called, paying back the notional plus the coupon, if the stock
    is at or above the autocall barrier. Otherwise the coupon is paid if the
    stock is at or above the coupon barrier. With memory, a paid coupon also
    pays the coupons missed on earlier dates. A note that is never called
    repays the notional at maturity, unless the knock-in barrier was breached
    and the stock ends below its initial price, in which case the repayment is
    notional x final price / initial price.

    All barriers are fractions of the stock price on the start date. A Phoenix
    has a coupon barrier below the autocall barrier. A classic autocall, which
    pays the accumulated coupons only when called, has the coupon barrier equal
    to the autocall barrier and memory."""

    def __init__(
        self,
        start_dt: Date,
        maturity_dt: Date,
        freq_type: FrequencyTypes,
        coupon: float,
        autocall_barrier: Union[float, list] = 1.0,
        coupon_barrier: Union[float, None] = None,
        memory: bool = False,
        knock_in_barrier: Union[float, None] = None,
        knock_in_type: KnockInTypes = KnockInTypes.CONTINUOUS,
        notional: float = 1.0,
        calendar_type: CalendarTypes = CalendarTypes.WEEKEND,
        bus_day_adjust_type: BusDayAdjustTypes = BusDayAdjustTypes.FOLLOWING,
        date_gen_rule_type: DateGenRuleTypes = DateGenRuleTypes.BACKWARD,
    ) -> None:
        """Create the autocallable. Observation dates are generated from the
        start date to the maturity date with the given frequency, and the last
        one is the maturity date.

        coupon is paid on each observation date as a fraction of the notional
        (it is not annualised). autocall_barrier is one level for every date
        or a list with one level per observation date, which allows step-down
        barriers; use np.inf for dates on which the note can not be called.
        coupon_barrier defaults to the autocall barriers, so that coupons are
        paid only when the note is called. knock_in_barrier None
        means the notional is protected."""

        check_argument_types(self.__init__, locals())

        if maturity_dt <= start_dt:
            raise FinError("Maturity date must be after the start date.")

        if notional <= 0.0:
            raise FinError("Notional must be positive.")

        self.start_dt = start_dt
        self.maturity_dt = maturity_dt
        self.freq_type = freq_type
        self.coupon = coupon
        self.memory = memory
        self.knock_in_barrier = knock_in_barrier
        self.knock_in_type = knock_in_type
        self.notional = notional
        self.calendar_type = calendar_type
        self.bus_day_adjust_type = bus_day_adjust_type
        self.date_gen_rule_type = date_gen_rule_type

        schedule = Schedule(
            start_dt,
            maturity_dt,
            freq_type,
            calendar_type,
            bus_day_adjust_type,
            date_gen_rule_type,
        ).generate()

        self.observation_dts = [dt for dt in schedule if dt > start_dt]
        num_obs = len(self.observation_dts)

        if np.ndim(autocall_barrier) == 0:
            barriers = np.full(num_obs, float(autocall_barrier))
        else:
            barriers = np.array(autocall_barrier, dtype=float)
            if barriers.shape != (num_obs,):
                raise FinError(f"Need one autocall barrier per observation date ({num_obs}).")

        if np.any(np.isnan(barriers)) or np.any(barriers < 0.0):
            raise FinError("Autocall barriers must be non-negative.")

        self.autocall_barriers = barriers

        if coupon_barrier is not None and not coupon_barrier >= 0.0:
            raise FinError("Coupon barrier must be non-negative.")

        # Without a coupon barrier, coupons are paid only when the note is called.
        self.coupon_barriers = barriers.copy() if coupon_barrier is None else np.full(num_obs, coupon_barrier)

        if knock_in_barrier is not None and not 0.0 < knock_in_barrier <= 1.0:
            raise FinError("Knock-in barrier must be in (0, 1].")

    ###########################################################################

    def value(
        self,
        value_dt: Date,
        stock_price: float,
        discount_curve: DiscountCurve,
        dividend_curve: DiscountCurve,
        model: Model,
        num_paths: int = 200_000,
        seed: int = 4242,
    ):
        """Value of the note by Monte Carlo, see value_mc. A fixed seed gives
        the same paths for bumped inputs, so the perturbation Greeks of
        EquityOption are stable."""

        return self.value_mc(
            value_dt, stock_price, discount_curve, dividend_curve, model, num_paths, seed
        ).value

    ###########################################################################

    def value_mc(
        self,
        value_dt: Date,
        stock_price: float,
        discount_curve: DiscountCurve,
        dividend_curve: DiscountCurve,
        model: Model,
        num_paths: int = 200_000,
        seed: int = 4242,
    ) -> MCResult:
        """Value the note by Monte Carlo under the Black-Scholes model.

        The stock is simulated exactly from one observation date to the next,
        with the drift taken from the discount and dividend curves over each
        period, so there is no time-discretisation error. Antithetic paths are
        used and the standard error is estimated from the pair averages.

        A continuously monitored knock-in is handled with the Brownian bridge:
        given the stock on two consecutive observation dates, the probability
        that it crossed the barrier in between is

            exp(-2 ln(S_1 / B) ln(S_2 / B) / (sigma^2 t)),

        so each path carries the probability that it never knocked in, instead
        of the result of a daily grid. This is exact for geometric Brownian
        motion.

        The note is valued on its start date, so value_dt must equal start_dt
        and stock_price is the initial price that the barriers refer to.
        """

        if not isinstance(value_dt, Date):
            raise FinError("Valuation date is not a Date")

        if value_dt != self.start_dt:
            raise FinError("Monte Carlo valuation requires value_dt == start_dt.")

        if stock_price <= 0.0:
            raise FinError("Stock price must be positive")

        if num_paths < 2:
            raise FinError("Number of paths must be at least 2")

        if not isinstance(model, BlackScholes):
            raise FinError("Monte Carlo valuation requires a BlackScholes model")

        check_curve_dt(value_dt, discount_curve)
        check_curve_dt(value_dt, dividend_curve)

        num_half_paths = (num_paths + 1) // 2
        sigma = max(model.volatility, 1.0e-12)
        rng = np.random.default_rng(seed)

        # The same normals drive both halves of each antithetic pair.
        num_obs = len(self.observation_dts)
        z = rng.standard_normal((num_obs, num_half_paths))

        pv_plus = self._path_values(value_dt, stock_price, discount_curve, dividend_curve, sigma, z)
        pv_minus = self._path_values(value_dt, stock_price, discount_curve, dividend_curve, sigma, -z)

        pair_values = 0.5 * (pv_plus + pv_minus) * self.notional

        return MCResult(float(np.mean(pair_values)), float(std_err(pair_values)))

    ###########################################################################

    def _path_values(self, value_dt, s0, discount_curve, dividend_curve, sigma, z):
        """Present value per unit notional of each simulated path."""

        num_half_paths = z.shape[1]
        s_prev = np.full(num_half_paths, s0)
        alive = np.ones(num_half_paths, dtype=bool)
        missed = np.zeros(num_half_paths)
        no_knock_in = np.ones(num_half_paths)
        pv = np.zeros(num_half_paths)

        knock_in_level = None if self.knock_in_barrier is None else self.knock_in_barrier * s0
        dt_prev = value_dt

        for i, dt in enumerate(self.observation_dts):

            t = option_years(dt_prev, dt)

            # Forward factor of the stock over the period from both curves.
            fwd = (dividend_curve.df(dt) / dividend_curve.df(dt_prev)) / (
                discount_curve.df(dt) / discount_curve.df(dt_prev)
            )
            s = s_prev * fwd * np.exp(-0.5 * sigma * sigma * t + sigma * np.sqrt(t) * z[i])

            if knock_in_level is not None and self.knock_in_type == KnockInTypes.CONTINUOUS:
                below = np.minimum(s_prev, s) <= knock_in_level
                log_prev = np.log(np.maximum(s_prev, knock_in_level) / knock_in_level)
                log_now = np.log(np.maximum(s, knock_in_level) / knock_in_level)
                p_cross = np.exp(-2.0 * log_prev * log_now / (sigma * sigma * t))
                no_knock_in *= np.where(below, 0.0, 1.0 - p_cross)

            df = discount_curve.df(dt)
            called = alive & (s >= self.autocall_barriers[i] * s0)
            paid = alive & (called | (s >= self.coupon_barriers[i] * s0))

            num_coupons = 1.0 + missed if self.memory else np.ones(num_half_paths)
            pv += df * np.where(paid, self.coupon * num_coupons, 0.0)
            pv += df * called
            missed = np.where(paid, 0.0, missed + 1.0)
            alive &= ~called

            s_prev = s
            dt_prev = dt

        # Notes that were never called repay at maturity.
        loss = np.maximum(1.0 - s_prev / s0, 0.0)

        if knock_in_level is None:
            redemption = np.ones(num_half_paths)
        elif self.knock_in_type == KnockInTypes.CONTINUOUS:
            redemption = 1.0 - (1.0 - no_knock_in) * loss
        else:
            redemption = 1.0 - (s_prev < knock_in_level) * loss

        pv += discount_curve.df(self.observation_dts[-1]) * np.where(alive, redemption, 0.0)

        return pv

    ###########################################################################

    def __repr__(self):
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("START DATE", self.start_dt)
        s += label_to_string("MATURITY DATE", self.maturity_dt)
        s += label_to_string("FREQUENCY TYPE", self.freq_type)
        s += label_to_string("COUPON", self.coupon)
        s += label_to_string("AUTOCALL BARRIERS", self.autocall_barriers)
        s += label_to_string("COUPON BARRIERS", self.coupon_barriers)
        s += label_to_string("MEMORY", self.memory)
        s += label_to_string("KNOCK-IN BARRIER", self.knock_in_barrier)
        s += label_to_string("KNOCK-IN TYPE", self.knock_in_type)
        s += label_to_string("NOTIONAL", self.notional)
        return s

    ###########################################################################

    def _print(self):
        print(self)


########################################################################################
