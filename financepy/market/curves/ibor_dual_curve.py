##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

import numpy as np
from scipy import optimize

from ...utils.error import FinError
from ...utils.date import Date
from ...utils.day_count import DayCount, DayCountTypes
from ...utils.helpers import label_to_string, times_from_dates
from ...utils.valuation_log import log_table, log_row, log_section, log_value
from ...market.curves.interpolator import InterpTypes, Interpolator
from ...market.curves.discount_curve import DiscountCurve
from ...products.rates.ibor_deposit import IborDeposit
from ...products.rates.ibor_fra import IborFRA
from ...products.rates.ibor_swap import IborSwap

FAST = True
RATE_TOL = 1e-10


class IborDualCurve(DiscountCurve):
    """IBOR projection curve calibrated with a fixed external discount curve.

    Node values are pseudo-discount factors, not zero-coupon bond prices.
    Deposits are simple-rate projection constraints (including synthetic
    short-end anchors), not OIS-discounted unsecured deposit PVs.
    Each instrument supplies one distinct projection node. Local interpolation
    supports sequential calibration; non-local interpolation uses global fit.
    Inputs must be unseasoned, constant-notional vanilla calibration swaps.
    Supply explicit short-end anchors; no synthetic quotes are invented.
    Rebuild after changing quotes, schedules or the external discount curve.
    """

    ##########################################################################

    def __init__(
        self,
        anchor_dt: Date,
        discount_curve: DiscountCurve,
        ibor_deposits: list,
        ibor_fras: list,
        ibor_swaps: list,
        interp_type: InterpTypes = InterpTypes.FLAT_FWD_RATES,
        curve_dc_type: DayCountTypes = DayCountTypes.ACT_365F,
        check_refit_flag: bool = False,
        global_fit: bool = False,
        do_build: bool = True,
        **kwargs,
    ) -> None:

        if not isinstance(anchor_dt, Date):
            raise FinError("Invalid anchor date.")

        if not isinstance(discount_curve, DiscountCurve):
            raise FinError("Invalid discount curve.")

        if discount_curve.anchor_dt != anchor_dt:
            raise FinError("Discount and projection curve anchor dates must match.")

        if not isinstance(curve_dc_type, DayCountTypes):
            raise FinError("Invalid curve day count.")

        if not isinstance(interp_type, InterpTypes):
            raise FinError("Invalid interpolation type.")

        self.anchor_dt = anchor_dt
        self.discount_curve = discount_curve
        self.curve_dc_type = curve_dc_type
        self._interp_type = interp_type
        self._optional_interp_params = dict(kwargs)
        self.global_fit = global_fit
        self.check_refit_flag = check_refit_flag
        self.used_deposits = list(ibor_deposits)
        self.used_fras = list(ibor_fras)
        self.used_swaps = list(ibor_swaps)
        self.is_built = False
        self._building = False
        self._interpolator = Interpolator(interp_type, **kwargs)
        self._times = np.array([0.0])
        self._dfs = np.array([1.0])
        self._df_dts = [anchor_dt]
        self._validate_inputs()

        if do_build:
            self.build_curve()

    ##########################################################################

    @property
    def times(self):
        """Return a copy of the curve node times."""

        return self._times.copy()

    ##########################################################################

    @property
    def dfs(self):
        """Return a copy of the curve projection factors."""

        return self._dfs.copy()

    ##########################################################################

    def _df(self, t):
        """Calculate the projection factor at the specified curve time."""

        if not self.is_built:
            if not self._building:
                raise FinError("Projection curve has not been built.")

        return super().df_t(t)

    ##########################################################################

    def _time(self, dt):
        """Convert a date into projection curve time."""

        t = times_from_dates(
            self.anchor_dt,
            dt,
            self.curve_dc_type,
        )

        return float(t)

    ##########################################################################

    @staticmethod
    def _swap_node_date(swap):
        """Determine the last date required from the projection curve."""

        end_dts = swap.float_leg.end_accrued_dts

        node_dt = max(end_dts)

        return node_dt

    ##########################################################################

    def _validate_inputs(self):
        """Validate calibration instruments and construct the curve grid."""

        records = []
        start_dts = []

        # Validate deposits

        for i, depo in enumerate(self.used_deposits):

            if not isinstance(depo, IborDeposit):
                raise FinError("Invalid deposit calibration instrument.")

            start_dt = depo.start_dt
            end_dt = depo.maturity_dt

            if start_dt < self.anchor_dt:
                raise FinError("Deposit starts before curve anchor date.")

            if end_dt <= start_dt:
                raise FinError("Invalid deposit maturity date.")

            if not np.isfinite(depo.deposit_rate):
                raise FinError("Invalid deposit rate.")

            start_dts.append(start_dt)
            records.append((end_dt, "DEPOSIT", i, depo))

        # Validate FRAs

        for i, fra in enumerate(self.used_fras):

            if not isinstance(fra, IborFRA):
                raise FinError("Invalid FRA calibration instrument.")

            start_dt = fra.start_dt
            end_dt = fra.maturity_dt

            if start_dt < self.anchor_dt:
                raise FinError("FRA starts before curve anchor date.")

            if end_dt <= start_dt:
                raise FinError("Invalid FRA maturity date.")

            if not np.isfinite(fra.fra_rate):
                raise FinError("Invalid FRA rate.")

            start_dts.append(start_dt)
            records.append((end_dt, "FRA", i, fra))

        # Validate swaps

        for i, swap in enumerate(self.used_swaps):

            if not isinstance(swap, IborSwap):
                raise FinError("Invalid swap calibration instrument.")

            start_dt = swap.effective_dt
            float_leg = swap.float_leg

            if start_dt < self.anchor_dt:
                raise FinError("Swap starts before curve anchor date.")

            if len(float_leg.start_accrued_dts) == 0:
                raise FinError("Swap has no floating accrual start dates.")

            if len(float_leg.end_accrued_dts) == 0:
                raise FinError("Swap has no floating accrual end dates.")

            if min(float_leg.start_accrued_dts) < self.anchor_dt:
                raise FinError("Seasoned swaps are not supported.")

            end_dt = self._swap_node_date(swap)

            if end_dt <= start_dt:
                raise FinError("Invalid swap maturity date.")

            if not np.isfinite(swap.fixed_leg.cpn):
                raise FinError("Invalid swap fixed rate.")

            start_dts.append(start_dt)
            records.append((end_dt, "SWAP", i, swap))

        # Check that calibration instruments have been supplied

        if len(records) == 0:
            raise FinError("No calibration instruments.")

        # Check that the short end of the curve is anchored

        if min(start_dts) != self.anchor_dt:
            raise FinError(
                "A calibration instrument must start on the anchor date."
            )

        # Sort calibration instruments by curve node date

        records.sort(key=self._record_node_date)

        # Construct the curve node dates

        node_dts = [self.anchor_dt]

        for record in records:
            node_dt = record[0]
            node_dts.append(node_dt)

        # Convert curve node dates to curve times

        node_times = self._date_times(node_dts)

        # Check that curve times are valid

        for t in node_times:

            if not np.isfinite(t):
                raise FinError("Invalid curve node time.")

        # Check that curve times are strictly increasing

        for i in range(1, len(node_times)):

            if node_times[i] <= node_times[i - 1]:
                raise FinError(
                    "Calibration node times must be strictly increasing."
                )

        self._records = records
        self._node_dates = node_dts
        self._node_times = node_times

    ##########################################################################

    @staticmethod
    def _record_node_date(record):
        return record[0]

    ##########################################################################

    def _date_times(self, dates):
        times = np.zeros(len(dates))
        for i in range(len(dates)):
            times[i] = self._time(dates[i])
        return times

    ##########################################################################

    def _discount_factors(self, dates):
        """Calculate discount factors using the external discount curve."""

        num_dates = len(dates)
        dfs = np.zeros(num_dates)

        # Use dates rather than curve times because the discount
        # and projection curves may use different day-count conventions.

        for i in range(num_dates):

            dt = dates[i]
            dfs[i] = self.discount_curve.df(dt)

        if not np.all(np.isfinite(dfs)):
            raise FinError("Non-finite external discount factors.")

        if np.any(dfs <= 0.0):
            raise FinError("External discount factors must be positive.")

        return dfs

    ##########################################################################

    def _prepare_calibration_cache(self):
        """Cache quantities that do not change during curve calibration."""

        self._swap_cache = []
        self._fixed_annuities = []

        for swap in self.used_swaps:

            fixed_leg = swap.fixed_leg
            float_leg = swap.float_leg

            # Calculate the fixed-leg annuity

            fixed_payment_dts = fixed_leg.payment_dts
            fixed_year_fracs = np.asarray(fixed_leg.year_fracs)

            if len(fixed_payment_dts) == 0:
                raise FinError("Empty fixed-leg schedule.")

            if len(fixed_payment_dts) != len(fixed_year_fracs):
                raise FinError("Invalid fixed-leg schedule.")

            fixed_dfs = self._discount_factors(fixed_payment_dts)

            fixed_annuity = np.dot(fixed_year_fracs, fixed_dfs)

            if not np.isfinite(fixed_annuity):
                raise FinError("Invalid fixed-leg annuity.")

            if fixed_annuity <= 0.0:
                raise FinError("Fixed-leg annuity must be positive.")

            self._fixed_annuities.append(fixed_annuity)

            # Check whether fast floating-leg valuation can be used

            if not self._can_use_fast_swap(fixed_leg, float_leg):
                self._swap_cache.append(None)
                continue

            # Extract the floating-leg schedule

            start_dts = float_leg.start_accrued_dts
            end_dts = float_leg.end_accrued_dts
            payment_dts = float_leg.payment_dts

            year_fracs = np.asarray(float_leg.year_fracs)
            spread = float_leg.spread

            if len(year_fracs) != len(start_dts):
                self._swap_cache.append(None)
                continue

            if not np.all(np.isfinite(year_fracs)):
                self._swap_cache.append(None)
                continue

            if np.any(year_fracs <= 0.0):
                self._swap_cache.append(None)
                continue

            # Calculate the floating-leg discount factors

            float_dfs = self._discount_factors(payment_dts)

            # Calculate the projection curve times

            start_times = self._date_times(start_dts)
            end_times = self._date_times(end_dts)

            # Calculate the present value of the floating spread
            # per unit of notional

            float_annuity = np.dot(year_fracs, float_dfs)
            spread_pv = spread * float_annuity

            # Store the cached quantities for this swap

            cache = (start_times, end_times, float_dfs, spread_pv)

            self._swap_cache.append(cache)

        self._fixed_annuities = np.asarray(self._fixed_annuities)

    ##########################################################################

    def _can_use_fast_swap(self, fixed, floating):
        """Check whether a swap is eligible for the fast valuation."""
        if not FAST:
            return False

        if getattr(floating, "spread", None) is None:
            return False

        starts = floating.start_accrued_dts
        ends = floating.end_accrued_dts
        payments = floating.payment_dts
        num_flows = len(starts)

        if num_flows == 0:
            return False
        if len(ends) != num_flows:
            return False
        if len(payments) != num_flows:
            return False

        for i in range(num_flows):
            if starts[i] < self.anchor_dt:
                return False
            if ends[i] <= starts[i]:
                return False
            if payments[i] < ends[i]:
                return False

        if fixed.notional != floating.notional:
            return False
        if fixed.notional <= 0.0:
            return False
        if getattr(fixed, "principal", 0.0) != 0.0:
            return False
        if getattr(floating, "principal", 0.0) != 0.0:
            return False

        return True

    ##########################################################################

    def _swap_rate_full(self, swap):
        return float(swap.swap_rate(self.anchor_dt, self.discount_curve, self))

    ##########################################################################

    def _swap_rate_fast(self, i):
        """Calculate the par swap rate using cached quantities."""

        cache = self._swap_cache[i]

        if cache is None:

            swap = self.used_swaps[i]
            swap_rate = self._swap_rate_full(swap)

        else:

            start_times, end_times, float_dfs, spread_pv = cache

            # Obtain the projection factors at the accrual dates

            start_dfs = self.df_t(start_times)
            end_dfs = self.df_t(end_times)

            # Calculate the forward interest payments per unit notional

            forward_returns = start_dfs / end_dfs - 1.0

            # Calculate the present value of the floating leg

            float_pv = np.dot(float_dfs, forward_returns)
            float_pv += spread_pv

            # Calculate the par swap rate

            fixed_annuity = self._fixed_annuities[i]
            swap_rate = float_pv / fixed_annuity

        return swap_rate

    ##########################################################################

    def _test_fast_valuation(self):
        """Test the fast swap valuation using a trial projection curve."""

        if not FAST:
            return

        times = self._node_times
        dates = self._node_dates

        # Construct a trial curve with non-constant zero rates

        zero_rates = 0.03 + 0.01 * times / (1.0 + times)

        log_dfs = -zero_rates * times

        # Install the trial projection curve

        self._install_grid(dates, times, log_dfs)

        # Compare fast and full swap valuations

        self._verify_fast_path()

    ##########################################################################

    def _verify_fast_path(self):
        """Check that fast swap valuation agrees with full valuation."""

        for i in range(len(self.used_swaps)):

            # Skip swaps that are not eligible for fast valuation

            if self._swap_cache[i] is None:
                continue

            swap = self.used_swaps[i]

            fast_rate = self._swap_rate_fast(i)
            full_rate = self._swap_rate_full(swap)

            # Check that the calculated rates are valid

            if not np.isfinite(full_rate):
                raise FinError("Invalid swap rate in full valuation.")

            if not np.isfinite(fast_rate):
                self._swap_cache[i] = None
                continue

            # Compare the fast and full valuation results

            rate_error = abs(fast_rate - full_rate)

            if rate_error > RATE_TOL:
                self._swap_cache[i] = None

    ##########################################################################

    def _instrument_error(self, record, full_valuation=False):
        """Calculate the calibration error in decimal rate units."""

        node_dt, kind, index, instrument = record

        if kind == "DEPOSIT":

            model_rate = instrument.fair_rate(self)
            market_rate = instrument.deposit_rate

        elif kind == "FRA":

            model_rate = instrument.fair_rate(self)
            market_rate = instrument.fra_rate

        elif kind == "SWAP":

            if full_valuation:
                model_rate = self._swap_rate_full(instrument)
            else:
                model_rate = self._swap_rate_fast(index)

            market_rate = instrument.fixed_leg.cpn

        else:

            raise FinError("Unknown calibration instrument type.")

        rate_error = model_rate - market_rate

        return rate_error

    ##########################################################################

    def _calibration_residuals(self, full_valuation=False):
        """Calculate one rate residual for each calibration instrument."""
        errors = np.zeros(len(self._records))

        for i in range(len(self._records)):
            errors[i] = self._instrument_error(self._records[i],
                                               full_valuation=full_valuation)

        return errors

    ##########################################################################

    def _install_grid(self, dates, times, log_dfs):
        """Install a new set of curve nodes and fit the interpolator."""

        self._df_dts = list(dates)
        self._times = np.array(times, dtype=float)

        # Convert log projection factors to projection factors

        log_dfs = np.asarray(log_dfs, dtype=float)

        with np.errstate(over="ignore", under="ignore"):
            dfs = np.exp(log_dfs)

        # Check that all projection factors are finite and positive

        if not np.all(np.isfinite(dfs)):
            raise FinError("Non-finite trial projection factors.")

        if np.any(dfs <= 0.0):
            raise FinError("Trial projection factors must be positive.")

        self._dfs = dfs

        # Fit the interpolator to the new curve nodes

        self.fit(self._times, self._dfs)

    ##########################################################################

    def build_curve(self, **kwargs):
        """Build the projection curve and refresh the calibration cache."""

        self.is_built = False
        self._building = True

        try:

            # Validate the discount curve and calibration instruments

            if self.discount_curve.anchor_dt != self.anchor_dt:
                raise FinError("Discount curve anchor date changed.")

            self._validate_inputs()

            # Initialise the interpolator

            self._optional_interp_params.update(kwargs)

            self._interpolator = Interpolator(
                self._interp_type,
                **self._optional_interp_params
            )

            # Prepare and verify the fast valuation cache

            self._prepare_calibration_cache()
            self._test_fast_valuation()

            # Select the calibration algorithm

            use_global_fit = self.global_fit

            if not Interpolator.suitable_for_bootstrap(self._interp_type):
                use_global_fit = True

            # Calibrate the projection curve

            if use_global_fit:
                self._build_curve_using_least_squares()
            else:
                self._build_curve_using_1d_solver()

            # Check calibration using full instrument valuation

            errors = self._calibration_residuals(full_valuation=True)
            self._check_rate_errors(errors)

            # Optionally check the instrument present values

            if self.check_refit_flag:
                self.check_refit()

            self.is_built = True

        finally:

            self._building = False

    ##########################################################################

    def _bootstrap_objective(self, x, record, dates, times, logs):
        """Install a trial final node and return its instrument error."""
        trial_logs = logs.copy()
        trial_logs.append(float(x))
        self._install_grid(dates, times, trial_logs)
        return float(self._instrument_error(record))

    ##########################################################################

    def _build_curve_using_1d_solver(self):
        """Bootstrap the projection curve in order of increasing maturity."""

        # The projection factor at the anchor date is unity

        log_dfs = [0.0]

        for j in range(len(self._records)):

            record = self._records[j]

            # Extend the curve by one node

            times = self._node_times[:j + 2]
            dates = self._node_dates[:j + 2]

            maturity_dt = dates[-1]

            # Estimate the new log projection factor using
            # a forward rate of 4 percent

            dt = times[-1] - times[-2]

            first_guess = log_dfs[-1] - 0.04 * dt

            # The secant method requires two initial guesses

            bump = max(1e-5, 0.001 * dt)
            second_guess = first_guess + bump

            args = (record, dates, times, log_dfs)

            # Solve for the new log projection factor

            try:

                result = optimize.root_scalar(
                    self._bootstrap_objective,
                    args=args,
                    method="secant",
                    x0=first_guess,
                    x1=second_guess,
                    xtol=1e-13,
                    maxiter=100,
                )

            except (ValueError, RuntimeError, OverflowError) as exc:

                raise FinError(
                    f"Bootstrap failed at {maturity_dt}: {exc}"
                ) from exc

            # Check that the solver has converged

            if not result.converged:
                raise FinError(
                    f"Bootstrap failed to converge at {maturity_dt}."
                )

            log_df = result.root

            if not np.isfinite(log_df):
                raise FinError(
                    f"Invalid log projection factor at {maturity_dt}."
                )

            # Install the solution and calculate the calibration error

            rate_error = self._bootstrap_objective(log_df, *args)

            if not np.isfinite(rate_error):
                raise FinError(
                    f"Invalid calibration error at {maturity_dt}."
                )

            if abs(rate_error) > RATE_TOL:
                raise FinError(
                    f"Bootstrap error at {maturity_dt}: {rate_error:.12g}"
                )

            # Store the calibrated log projection factor

            log_dfs.append(log_df)

        # Install the completed projection curve

        self._install_grid(
            self._node_dates,
            self._node_times,
            log_dfs,
        )

    ##########################################################################

    def _global_objective(self, x):
        """Calculate the calibration errors for a trial projection curve."""

        num_nodes = len(x) + 1

        log_dfs = np.zeros(num_nodes)

        # The projection factor at the anchor date is unity

        log_dfs[0] = 0.0

        # Set the remaining log projection factors

        log_dfs[1:] = x

        # Construct the trial projection curve

        self._install_grid(
            self._node_dates,
            self._node_times,
            log_dfs,
        )

        # Calculate the calibration errors

        errors = self._calibration_residuals()

        return errors

    ##########################################################################

    def _build_curve_using_least_squares(self):
        """Calibrate all projection curve nodes simultaneously."""

        # Assume an initial flat zero rate curve of 4 percent

        initial_zero_rate = 0.04

        times = self._node_times[1:]

        initial_log_dfs = -initial_zero_rate * times

        # Perform the global least-squares calibration

        result = optimize.least_squares(
            self._global_objective,
            initial_log_dfs,
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
            max_nfev=2000,
            x_scale="jac",
        )

        # Check that the optimisation has converged

        if not result.success:
            raise FinError(
                f"Global calibration failed: {result.message}"
            )

        # Extract the optimised log projection factors

        log_dfs = result.x

        # Install the calibrated curve and calculate the rate errors

        rate_errors = self._global_objective(log_dfs)

        # Check that all calibration instruments are repriced

        self._check_rate_errors(rate_errors)

    ##########################################################################

    def _check_rate_errors(self, residuals, tol=RATE_TOL):
        """Check that all calibration rate errors are within tolerance."""

        if len(residuals) != len(self._records):
            raise FinError("Incorrect number of calibration residuals.")

        for i in range(len(self._records)):

            record = self._records[i]

            end_dt, kind, index, instrument = record

            rate_error = residuals[i]

            if not np.isfinite(rate_error):
                raise FinError(f"{kind} {end_dt}: Non-finite rate error.")

            if abs(rate_error) > tol:

                name = getattr(instrument, "name", "")
                error_bp = rate_error * 10000.0

                raise FinError(
                    f"{kind} {name} {end_dt} not repriced: "
                    f"{error_bp:.12g} bp."
                )

    ##########################################################################

    def calibration_errors(self):
        """Return calibration errors in decimal interest-rate units."""

        if not self.is_built:
            if not self._building:
                raise FinError("Projection curve has not been built.")

        # Calculate calibration errors using full instrument valuation

        errors = self._calibration_residuals(full_valuation=True)

        return errors

    ##########################################################################

    def check_refit(
        self,
        depo_tol=RATE_TOL,
        fra_tol=RATE_TOL,
        swap_tol=RATE_TOL,
    ):
        """Check calibration rates and independently reprice FRAs and swaps.

        All tolerances are expressed in decimal interest-rate units.
        Deposits are treated as projection curve rate constraints.
        """

        errors = self.calibration_errors()

        # Check the calibration rate errors

        for j in range(len(self._records)):

            record = self._records[j]
            maturity_dt, kind, index, instrument = record

            if kind == "DEPOSIT":
                tolerance = depo_tol
            elif kind == "FRA":
                tolerance = fra_tol
            elif kind == "SWAP":
                tolerance = swap_tol
            else:
                raise FinError("Unknown calibration instrument type.")

            rate_error = errors[j]

            if not np.isfinite(rate_error):
                raise FinError("Non-finite calibration rate error.")

            if abs(rate_error) > tolerance:

                error_bp = rate_error * 10000.0

                raise FinError(
                    f"{kind} {maturity_dt} rate error: {error_bp:.12g} bp."
                )

        # Independently reprice the FRAs

        for fra in self.used_fras:

            pv = fra.value(
                self.anchor_dt,
                self.discount_curve,
                self,
            )

            day_count = DayCount(fra.accrual_dc_type)

            accrual_factor = day_count.year_frac(
                fra.start_dt,
                fra.maturity_dt,
            )[0]

            df = self.discount_curve.df(fra.maturity_dt)

            pv_scale = abs(fra.notional) * accrual_factor * df

            if not np.isfinite(pv_scale) or pv_scale <= 0.0:
                raise FinError("Invalid FRA PV scale.")

            if not np.isfinite(pv):
                raise FinError("Non-finite FRA present value.")

            rate_error = pv / pv_scale

            if abs(rate_error) > fra_tol:
                raise FinError(
                    f"FRA {fra.maturity_dt} full PV check failed: PV={pv}."
                )

        # Independently reprice the swaps

        for i in range(len(self.used_swaps)):

            swap = self.used_swaps[i]

            pv = swap.value(
                self.anchor_dt,
                self.discount_curve,
                self,
                None,
            )

            notional = abs(swap.fixed_leg.notional)
            fixed_annuity = self._fixed_annuities[i]

            pv_scale = notional * fixed_annuity

            if not np.isfinite(pv_scale) or pv_scale <= 0.0:
                raise FinError("Invalid swap PV scale.")

            if not np.isfinite(pv):
                raise FinError("Non-finite swap present value.")

            rate_error = pv / pv_scale

            if abs(rate_error) > swap_tol:
                raise FinError(
                    f"Swap {swap.maturity_dt} full PV check failed: PV={pv}."
                )

    ##########################################################################

    def log_curve(self, level=3):
        """Log the calibration instruments and projection curve nodes."""

        log_section("IBOR Projection Curve")

        log_value(
            "Anchor Date", self.anchor_dt,
            "Curve Day Count", self.curve_dc_type,
            level=1,
        )

        # Log the calibration instruments

        log_table(
            "Type",
            "Start Date",
            "End Date",
            "Rate (%)",
            level=2,
        )

        for record in self._records:

            end_dt, kind, index, instrument = record

            if kind == "DEPOSIT":

                start_dt = instrument.start_dt
                rate = instrument.deposit_rate

            elif kind == "FRA":

                start_dt = instrument.start_dt
                rate = instrument.fra_rate

            elif kind == "SWAP":

                start_dt = instrument.effective_dt
                rate = instrument.fixed_leg.cpn

            else:

                raise FinError("Unknown calibration instrument type.")

            log_row(kind, start_dt, end_dt, rate * 100.0)

        # Log the calibrated projection curve

        log_table(
            "Date",
            "Time (Years)",
            "Projection Factor",
            level=level,
        )

        for i in range(len(self._df_dts)):

            node_dt = self._df_dts[i]
            node_time = self._times[i]
            projection_factor = self._dfs[i]

            log_row(node_dt, node_time, projection_factor)

    ##########################################################################

    def __repr__(self):
        """Return a description of the IBOR projection curve."""

        text = label_to_string("OBJECT TYPE", type(self).__name__)
        text += label_to_string("ANCHOR DATE", self.anchor_dt)
        text += label_to_string("CURVE DAY COUNT", self.curve_dc_type)
        text += label_to_string("INTERP TYPE", self._interp_type)
        text += label_to_string("IS BUILT", self.is_built)

        if self.is_built:

            text += "\n"
            text += "NODE DATE       TIME          PROJECTION FACTOR\n"

            for i in range(len(self._times)):

                node_dt = self._df_dts[i]
                node_time = self._times[i]
                projection_factor = self._dfs[i]

                text += (
                    f"{str(node_dt):15s} "
                    f"{node_time:12.8f} "
                    f"{projection_factor:16.12f}\n"
                )

        return text

    ##########################################################################

    def _print(self):
        print(self)
