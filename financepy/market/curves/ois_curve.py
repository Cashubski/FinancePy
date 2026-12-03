##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

import copy

import numpy as np
from scipy import optimize

from ...utils.error import FinError
from ...utils.date import Date
from ...utils.day_count import DayCountTypes
from ...utils.helpers import label_to_string
from ...utils.helpers import times_from_dates
from ...utils.helpers import check_argument_types
from ...utils.helpers import _func_name

from ...utils.valuation_log import log_table, log_row, log_section, log_value

from ...market.curves.interpolator import InterpTypes, Interpolator
from ...market.curves.discount_curve import DiscountCurve

from ...products.rates.ibor_deposit import IborDeposit
from ...products.rates.ois import OIS
from ...products.rates.ois_future import OISFuture
from ...products.rates.ibor_fra import IborFRA

SWAP_TOL = 1e-8
FAST = True

##############################################################################


def _fois(oir, *args):
    """Extract the implied overnight index rate assuming it is flat over
    period in question."""

    target_ois_rate = args[0]
    day_counter = args[1]
    date_schedule = args[2]

    start_dt = date_schedule[0]
    end_dt = date_schedule[-1]

    df = 1.0
    prev_dt = date_schedule[0]
    for dt in date_schedule[1:]:
        year_frac = day_counter.year_frac(prev_dt, dt)
        df = df * (1.0 + oir * year_frac)

    period = day_counter.year_frac(start_dt, end_dt)

    ois_rate = (df - 1.0) / period
    diff = ois_rate - target_ois_rate
    return diff


########################################################################################


def _f(df, *args):
    """Root search objective function for OIS"""

    if not np.isfinite(df) or df <= 0.0:
        return 1e10
    curve = args[0]
    value_dt = args[1]
    swap = args[2]
    curve.set_last_df(df)

    # For discount that need a fit function, we fit it now
    curve.fit(curve._times, curve._dfs)
    v_swap = swap.value(value_dt, curve, None)
    notional = swap.fixed_leg.notional
    v_swap /= notional
    return v_swap


########################################################################################


def _f_fast(df, curve, swap_index):
    """Normalised fixed-minus-floating PV for a telescoping OIS."""
    if not np.isfinite(df) or df <= 0.0:
        return 1e10
    curve.set_last_df(df)
    curve.fit(curve._times, curve._dfs)
    times, accruals = curve._swap_flow_cache[swap_index]
    dfs = curve.df_t(times)
    cpn = curve.used_swaps[swap_index].fixed_leg.cpn
    return cpn * np.dot(accruals, dfs[2:]) + dfs[1] - dfs[0]


def _g(df, curve, future, target_rate):
    """Forward-rate residual for a trial futures maturity discount factor."""
    if not np.isfinite(df) or df <= 0.0:
        return 1e10
    curve.set_last_df(df)
    curve.fit(curve._times, curve._dfs)
    return future.fair_rate(curve) - target_rate


########################################################################################


class OISCurve(DiscountCurve):
    """Constructs a discount curve as implied by the prices of Overnight
    Index Rate swaps. The curve date is the date on which we are
    performing the valuation based on the information available on the
    curve date. Typically it is the date on which an amount of 1 unit paid
    has a present value of 1. This class inherits from DiscountCurve
    and so it has all of the methods that that class has.

    The construction of the curve is assumed to depend on just the OIS curve,
    i.e. it does not include information from Ibor-OIS basis swaps. For this
    reason I call it a one-curve.
    """

    ####################################################################################

    def __init__(
        self,
        anchor_dt: Date,
        ois_deposits: list,
        ois_futures: list,
        ois_swaps: list,
        interp_type: InterpTypes = InterpTypes.FLAT_FWD_RATES,
        check_refit_flag: bool = False,
        curve_dc_type: DayCountTypes = DayCountTypes.ACT_365F,
        global_fit: bool = False,
        **kwargs,
    ) -> None:  # Set to True to test it works
        """Create an instance of an overnight index rate swap curve given a
        valuation date, deposits, quoted OIS futures and OIS rates. Each future
        must carry its futures_price and volatility. Unused groups should be empty lists. The default
        interpolation is flat instantaneous forward rates between curve nodes.

        The curve will assign a discount factor of 1.0 to the valuation date.
        """

        check_argument_types(getattr(self, _func_name(), None), locals())

        self.anchor_dt = anchor_dt
        self._interp_type = interp_type
        self.global_fit = global_fit
        self._validate_inputs(list(ois_deposits), list(ois_futures), list(ois_swaps))
        self.check_refit_flag = check_refit_flag
        self._interpolator = None
        self.curve_dc_type = curve_dc_type
        self._optional_interp_params = dict(kwargs)
        self.build_curve(**kwargs)

    ####################################################################################

    @property
    def times(self) -> np.ndarray:
        """
        Accessor for the internal array of times (in years) from the anchor date.

        Returns
        -------
        np.ndarray
            Copy of the internal times array.
        """
        return self._times.copy()

    @property
    def dfs(self) -> np.ndarray:
        """
        Accessor for the internal array of discount factors corresponding to times.

        Returns
        -------
        np.ndarray
            Copy of the internal discount factors array.
        """
        return self._dfs.copy()

    ####################################################################################

    def build_curve(self, **kwargs):
        """Use a sequential bootstrap or a simultaneous global fit."""

        self._optional_interp_params.update(kwargs)
        kwargs = self._optional_interp_params

        # Convert quoted futures prices once per calibration, not once per
        # optimiser evaluation. Volatility is held fixed during the fit.
        self._future_target_rates = np.asarray([
            f.fwd_rate()
            for f in self.used_futures
        ], dtype=float)

        self._precompute_swap_flows()

        if not self._uses_global_fit():
            self._build_curve_using_1d_solver(**kwargs)
        else:
            self._build_curve_using_least_squares(**kwargs)

    ####################################################################################

    def _uses_global_fit(self):
        return self.global_fit or not Interpolator.suitable_for_bootstrap(
            self._interp_type
        )

    ####################################################################################

    def _calibration_node_dates(self):
        dates = [d.maturity_dt for d in self.used_deposits]
        dates += [f.maturity_dt for f in self.used_futures]
        dates += [self._swap_node_date(s) for s in self.used_swaps]
        dates.sort()
        if any(b <= a for a, b in zip(dates, dates[1:])):
            raise FinError("Duplicate calibration node dates: select one instrument per node.")
        if dates[0] <= self.anchor_dt:
            raise FinError("Calibration nodes must be after the anchor date.")
        return [self.anchor_dt] + dates

    ####################################################################################

    @staticmethod
    def _swap_node_date(swap):
        return max(swap.fixed_leg.payment_dts[-1],
                   swap.float_leg.payment_dts[-1])

    ####################################################################################

    def _precompute_swap_flows(self):
        """Cache times and fixed accruals for swaps with telescoping float legs.

        Delayed payments, floating spreads or non-contiguous accrual periods
        require the ordinary OIS valuation method instead.
        """
        self._swap_flow_cache = []

        for swap in self.used_swaps:
            fixed = swap.fixed_leg
            floating = swap.float_leg

            starts = getattr(floating, "start_accrued_dts", [])
            ends = getattr(floating, "end_accrued_dts", [])

            pay = floating.payment_dts

            eligible = (
                FAST
                and len(starts) == len(ends) == len(pay) > 0
                and starts[0] == swap.effective_dt
                and starts[0] >= self.anchor_dt
                and all(a == b for a, b in zip(starts[1:], ends[:-1]))
                and all(a == b for a, b in zip(ends, pay))
                and getattr(floating, "spread", None) == 0.0
                and len(fixed.payment_dts) == len(fixed.year_fracs) > 0
                and all(dt > self.anchor_dt for dt in fixed.payment_dts)
                and fixed.notional == floating.notional
                and getattr(fixed, "principal", 0.0) == 0.0
                and getattr(floating, "principal", 0.0) == 0.0
            )
            if not eligible:
                self._swap_flow_cache.append(None)
                continue

            dates = [starts[0], ends[-1], *fixed.payment_dts]
            times = np.asarray([times_from_dates(self.anchor_dt, dt,
                               self.curve_dc_type) for dt in dates], dtype=float)
            accruals = np.asarray(fixed.year_fracs, dtype=float)
            self._swap_flow_cache.append((times, accruals))

        # All fast swaps share a single vectorised discount-factor evaluation
        # during global fitting. The matrix contains fixed-leg accrual weights.
        self._fast_indices = [i for i, c in enumerate(self._swap_flow_cache)
                              if c is not None]

        if self._fast_indices:
            self._fast_times = np.unique(np.concatenate([
                self._swap_flow_cache[i][0] for i in self._fast_indices]))
            n = len(self._fast_indices)
            self._fast_annuity = np.zeros((n, len(self._fast_times)))
            self._fast_start = np.empty(n, dtype=int)
            self._fast_end = np.empty(n, dtype=int)
            for row, i in enumerate(self._fast_indices):
                times, accruals = self._swap_flow_cache[i]
                idx = np.searchsorted(self._fast_times, times)
                self._fast_start[row], self._fast_end[row] = idx[:2]
                np.add.at(self._fast_annuity[row], idx[2:], accruals)

    ####################################################################################

    def _swap_rate_errors(self):
        """Return par-rate residuals, using cached flows when possible."""
        out = np.empty(len(self.used_swaps))
        if self._fast_indices:
            dfs = self.df_t(self._fast_times)
            annuity = self._fast_annuity @ dfs
            rates = (dfs[self._fast_start] - dfs[self._fast_end]) / annuity
            coupons = np.array([self.used_swaps[i].fixed_leg.cpn
                                for i in self._fast_indices])
            out[self._fast_indices] = rates - coupons
        for i, swap in enumerate(self.used_swaps):
            if self._swap_flow_cache[i] is None:
                out[i] = swap.swap_rate(self.anchor_dt, self) - swap.fixed_leg.cpn
        return out

    ####################################################################################

    def _build_curve_using_least_squares(self, **kwargs):
        """Fit all non-anchor discount factors simultaneously."""
        refit = self.check_refit_flag

        # All instruments contribute nodes, irrespective of instrument type.
        # A flat zero-rate seed avoids the block-order restriction of the
        # sequential bootstrap when futures and OIS are interleaved.
        self._df_dts = self._calibration_node_dates()
        self._times = np.asarray([
            times_from_dates(self.anchor_dt, dt, self.curve_dc_type)
            for dt in self._df_dts
        ], dtype=float)

        if np.any(np.diff(self._times) <= 0.0):
            raise FinError("Curve node times must be strictly increasing.")

        self._dfs = np.exp(-0.04 * self._times)

        self._interpolator = Interpolator(self._interp_type, **kwargs)

        self.fit(self._times, self._dfs)

        def objective(log_dfs):

            self._dfs[1:] = np.exp(log_dfs)

            self.fit(self._times, self._dfs)

            short_errors = [d.fair_rate(self) - d.deposit_rate
                            for d in self.used_deposits]

            short_errors += [f.fair_rate(self) - target
                             for f, target in zip(self.used_futures,
                                                  self._future_target_rates)]

            return np.concatenate((short_errors, self._swap_rate_errors()))

        result = optimize.least_squares(
            objective, np.log(self._dfs[1:]),
            ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=1000,
        )
        errors = objective(result.x)

        if (not result.success or not np.all(np.isfinite(errors))
                or np.max(np.abs(errors)) > SWAP_TOL):
            raise FinError(f"Global OIS fit failed: {result.message}; "
                           f"max rate error={np.max(np.abs(errors))*1e4:.8g} bp")

        if refit:
            self.check_refit(SWAP_TOL, SWAP_TOL)

    ####################################################################################

    def _validate_inputs(self, ois_deposits, ois_futures, ois_swaps):
        """Validate the OIS calibration instruments."""

        num_depos = len(ois_deposits)
        num_futures = len(ois_futures)
        num_swaps = len(ois_swaps)

        depo_start_dt = self.anchor_dt
        swap_start_dt = self.anchor_dt

        if num_depos + num_futures + num_swaps == 0:
            raise FinError("No calibration instruments.")

        # Validation of the inputs.
        if num_depos > 0:

            depo_start_dt = ois_deposits[0].start_dt

            for depo in ois_deposits:

                if isinstance(depo, IborDeposit) is False:
                    raise FinError("Deposit is not of type IborDeposit")

                start_dt = depo.start_dt

                if start_dt < self.anchor_dt:
                    raise FinError("First deposit starts before value date.")

                if start_dt < depo_start_dt:
                    depo_start_dt = start_dt

            for depo in ois_deposits:
                start_dt = depo.start_dt
                end_dt = depo.maturity_dt
                if start_dt >= end_dt:
                    raise FinError("First deposit ends on or before it begins")

        # Ensure order of depos
        if num_depos > 1:

            prev_dt = ois_deposits[0].maturity_dt
            for depo in ois_deposits[1:]:
                next_dt = depo.maturity_dt
                if next_dt <= prev_dt:
                    raise FinError("Deposits must be in increasing maturity")
                prev_dt = next_dt

        # REMOVED THIS AS WE WANT TO ANCHOR CURVE AT VALUATION DATE
        # USE A SYNTHETIC DEPOSIT TO BRIDGE GAP FROM VALUE DATE TO SETTLEMENT DATE
        # Ensure that valuation date is on or after first deposit start date
        # Ensure that valuation date is on or after first deposit start date
        # if num_depos > 1:
        #    if ois_deposits[0].start_dt > self.anchor_dt:
        #     raise FinError("Valuation date must not be before first deposit settles.")

        # Validation of the inputs.
        for future in ois_futures:
            if not isinstance(future, OISFuture):
                raise FinError("Future is not of type OISFuture")
            if future.start_dt < self.anchor_dt:
                raise FinError("Partially realised futures are not supported.")
            # Validate the quote and volatility.
            future.fwd_rate()

        if num_futures > 1:
            for a, b in zip(ois_futures, ois_futures[1:]):
                if b.maturity_dt <= a.maturity_dt:
                    raise FinError("Futures must be in increasing maturity")

        if num_swaps > 0:

            swap_start_dt = ois_swaps[0].effective_dt

            for swap in ois_swaps:

                if isinstance(swap, OIS) is False:
                    raise FinError("Swap is not of type FinOIS")

                start_dt = swap.effective_dt
                if start_dt < self.anchor_dt:
                    raise FinError("Swaps starts before valuation date.")

                if swap.effective_dt < swap_start_dt:
                    swap_start_dt = swap.effective_dt

        if num_swaps > 1:

            # Swaps must be increasing in tenor/maturity
            prev_dt = self._swap_node_date(ois_swaps[0])
            for swap in ois_swaps[1:]:
                next_dt = self._swap_node_date(swap)
                if next_dt <= prev_dt:
                    raise FinError("Swaps must be in increasing maturity")
                prev_dt = next_dt

        if not self._uses_global_fit():
            if num_depos and num_futures:
                if ois_futures[0].maturity_dt <= ois_deposits[-1].maturity_dt:
                    raise FinError("First future must mature after last deposit.")

            if num_swaps > 0:

                if num_futures > 0:
                    last_short_dt = ois_futures[-1].maturity_dt

                elif num_depos > 0:
                    last_short_dt = ois_deposits[-1].maturity_dt

                else:
                    last_short_dt = self.anchor_dt

                first_swap_dt = self._swap_node_date(ois_swaps[0])

                if first_swap_dt <= last_short_dt:
                    raise FinError(
                        "First OIS curve node must be after "
                        "last deposit or futures maturity."
                    )

        if swap_start_dt > self.anchor_dt:

            if num_depos == 0:
                raise FinError("Need a deposit rate to pin down short end.")

            if depo_start_dt > self.anchor_dt:
                first_depo = ois_deposits[0]
                if first_depo.start_dt > self.anchor_dt:
                    #                    print("Inserting synthetic deposit")
                    synthetic_deposit = copy.deepcopy(first_depo)
                    synthetic_deposit.start_dt = self.anchor_dt
                    synthetic_deposit.maturity_dt = first_depo.start_dt
                    ois_deposits.insert(0, synthetic_deposit)
                    num_depos += 1

        # Now determine which instruments are used
        self.used_deposits = ois_deposits
        self.used_futures = ois_futures
        self.used_swaps = ois_swaps

    ####################################################################################

    def _build_curve_using_1d_solver(self, **kwargs):
        """Construct the discount curve using a bootstrap approach. This is
        the non-linear slower method that allows the user to choose a number
        of interpolation approaches between the swap rates and other rates. It
        involves the use of a solver."""

        self._interpolator = Interpolator(self._interp_type, **kwargs)
        self._times = np.array([])
        self._dfs = np.array([])
        curve_dc_type = self.curve_dc_type

        # time zero is now.
        t_mat = 0.0
        df_mat = 1.0
        self._times = np.append(self._times, 0.0)
        self._dfs = np.append(self._dfs, df_mat)
        self.fit(self._times, self._dfs)

        self._df_dts = [self.anchor_dt]

        for depo in self.used_deposits:
            t_set = times_from_dates(self.anchor_dt, depo.start_dt, curve_dc_type)
            t_mat = times_from_dates(self.anchor_dt, depo.maturity_dt, curve_dc_type)
            if t_set <= self._times[-1]:
                df_mat = depo.maturity_df() * self.df(depo.start_dt)
                self._times = np.append(self._times, t_mat)
                self._dfs = np.append(self._dfs, df_mat)
            else:
                self._times = np.append(self._times, t_mat)
                self._dfs = np.append(self._dfs, df_mat)

                def deposit_objective(df):
                    if not np.isfinite(df) or df <= 0.0:
                        return 1e10
                    self.set_last_df(df)
                    self.fit(self._times, self._dfs)
                    return self.df(depo.maturity_dt) / self.df(depo.start_dt) - depo.maturity_df()
                df_mat = optimize.newton(deposit_objective, x0=df_mat,
                                         tol=SWAP_TOL, maxiter=100)
                self.set_last_df(df_mat)
            self.fit(self._times, self._dfs)

            self._df_dts.append(depo.maturity_dt)

        for future, target in zip(self.used_futures, self._future_target_rates):
            t_set = times_from_dates(self.anchor_dt, future.start_dt,
                                     curve_dc_type)
            t_mat = times_from_dates(self.anchor_dt, future.maturity_dt,
                                     curve_dc_type)
            if t_mat <= self._times[-1]:
                raise FinError("Future node must extend the curve.")

            if t_set <= self._times[-1]:
                # The start discount factor is already determined by a
                # local, extension-preserving interpolator.
                df_mat = self.df(future.start_dt) / (
                    1.0 + future.accrual_factor * target)
                self._times = np.append(self._times, t_mat)
                self._dfs = np.append(self._dfs, df_mat)
            else:
                # The start DF also depends on the new maturity node.
                self._times = np.append(self._times, t_mat)
                self._dfs = np.append(self._dfs, df_mat)
                df_mat = optimize.newton(
                    _g, x0=df_mat, args=(self, future, target),
                    tol=SWAP_TOL, maxiter=100)
                self.set_last_df(df_mat)

            self.fit(self._times, self._dfs)
            self._df_dts.append(future.maturity_dt)

        for i, swap in enumerate(self.used_swaps):
            # I use the last_payment_dt in case a date has been adjusted fwd
            # over a holiday as the maturity date is usually not adjusted CHECK
            maturity_dt = self._swap_node_date(swap)
            #            t_mat = (maturity_dt - self.anchor_dt) / G_DAYS_IN_YEAR
            t_mat = times_from_dates(self.anchor_dt, maturity_dt, curve_dc_type)

            self._times = np.append(self._times, t_mat)
            self._dfs = np.append(self._dfs, df_mat)

            if self._swap_flow_cache[i] is not None:
                objective = _f_fast
                argtuple = (self, i)
            else:
                objective = _f
                argtuple = (self, self.anchor_dt, swap)

            df_mat = optimize.newton(
                objective,
                x0=df_mat,
                fprime=None,
                args=argtuple,
                tol=SWAP_TOL,
                maxiter=50,
                fprime2=None,
                full_output=False,
            )

            self.set_last_df(df_mat)
            self.fit(self._times, self._dfs)

            self._df_dts.append(maturity_dt)

        if self.check_refit_flag is True:
            self.check_refit(SWAP_TOL, SWAP_TOL)

    ####################################################################################

    def check_refit(self, future_tol, swap_tol):
        """Ensure the OIS curve reprices its calibration instruments."""

        for depo in self.used_deposits:

            df_start = self.df(depo.start_dt)
            df_end = self.df(depo.maturity_dt)

            residual = df_end / df_start - depo.maturity_df()

            if not np.isfinite(residual) or abs(residual) > future_tol:
                raise FinError(
                    f"Deposit not repriced: {depo.maturity_dt}, "
                    f"residual={residual:.12e}"
                )

        for future in self.used_futures:
            target = future.fwd_rate(self.anchor_dt, future.futures_price,
                                     future.volatility)
            residual = future.fair_rate(self) - target
            if not np.isfinite(residual) or abs(residual) > future_tol:
                raise FinError(
                    f"Future not repriced: {future.maturity_dt}, "
                    f"rate residual={residual:.12e}"
                )

        for swap in self.used_swaps:

            v = swap.value(self.anchor_dt, self, None)
            v /= swap.fixed_leg.notional

            if not np.isfinite(v) or abs(v) > swap_tol:
                raise FinError(
                    f"OIS not repriced: {swap.maturity_dt}, "
                    f"residual={v:.12e}"
                )

    ####################################################################################

    def log_curve(self, level=3):
        """Print out the details of the OIS curve."""

        log_section("OIS Curve")

        log_value(
            "Anchor Date", self.anchor_dt,
            "Curve Day Count", self.curve_dc_type,
            level=1,
        )

        log_table(
            "Type",
            "Start Date",
            "End Date",
            "Rate (%)",
            level=2,
        )

        for depo in self.used_deposits:
            log_row("DEPOSITS", depo.start_dt, depo.maturity_dt, depo.deposit_rate*100)

        for future in self.used_futures:
            rate = future.fwd_rate(self.anchor_dt, future.futures_price,
                                   future.volatility)
            log_row("FUTURES", future.start_dt, future.maturity_dt, rate*100)

        for swap in self.used_swaps:
            log_row("OIS", swap.effective_dt, swap.maturity_dt, swap.fixed_leg.cpn*100)

        log_table(
            "Date",
            "Time (Years)",
            "Discount Factor",
            level=3,
        )

        for dt, t, df in zip(self._df_dts, self._times, self._dfs):
            log_row(dt, t, df)

    ####################################################################################

    def __repr__(self):
        """Print out the details of the OIS curve."""

        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("VALUATION DATE", self.anchor_dt)

        for depo in self.used_deposits:
            s += label_to_string("DEPOSIT", "")
            s += depo.__repr__()

        for future in self.used_futures:
            s += label_to_string("FUTURE", "")
            s += future.__repr__()

        for swap in self.used_swaps:
            s += label_to_string("OIS", "")
            s += swap.__repr__()

        num_points = len(self._times)

        s += label_to_string("INTERP TYPE", self._interp_type)

        s += label_to_string("GRID TIMES", "GRID DFS")
        for i in range(0, num_points):
            s += label_to_string(f"{self._times[i]:10.6f}", f"{self._dfs[i]:12.10f}")

        return s

    ####################################################################################

    def _print(self):
        """Simple print function for backward compatibility."""
        print(self)


########################################################################################
