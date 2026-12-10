from math import erf, erfc, exp, log, pi, sqrt

import numba as nb
import numpy as np

_SQRT_2 = sqrt(2.0)
_HALF_LOG_2PI = 0.5 * log(2.0 * pi)


@nb.njit(cache=True)
def _norm_cdf(x: float) -> float:
    """Numba-compatible scalar normal CDF."""
    return 0.5 * (1.0 + erf(x / _SQRT_2))


@nb.njit(cache=True)
def _log_norm_cdf(x: float) -> float:
    """Numba-compatible log of the scalar normal CDF, finite in the lower
    tail where _norm_cdf underflows to zero."""
    if x > -35.0:
        return log(0.5 * erfc(-x / _SQRT_2))

    # erfc underflows below about -37; use the asymptotic expansion
    # N(x) = phi(x) / |x| * (1 - 1/x^2 + 3/x^4 - 15/x^6 + 105/x^8 ...)
    # whose next term is below 1e-12 at x = -35.
    x2 = x * x
    series = 1.0 - 7.0 / x2
    series = 1.0 - 5.0 / x2 * series
    series = 1.0 - 3.0 / x2 * series
    series = 1.0 - 1.0 / x2 * series
    return -0.5 * x2 - log(-x) - _HALF_LOG_2PI + log(series)


@nb.njit(cache=True)
def _power_times_cdf(log_power: float, x: float) -> float:
    """exp(log_power) * N(x) formed in log space. At low volatility the
    power overflows while N(x) underflows and inf * 0 gives NaN, although
    the product itself is bounded."""
    return exp(log_power + _log_norm_cdf(x))


@nb.njit(cache=True)
def _fx_barrier_price_scalar(
    s0: float,
    k: float,
    h: float,
    t: float,
    df: float,
    dq: float,
    volatility: float,
    num_obs_per_year: int,
    barrier_type: int,
) -> float:
    """Price one FX barrier option for one spot value."""

    # Preserve the existing implementation's minimum volatility,
    # but apply it before sigma_root_t and v2 are calculated.
    sigma = max(abs(volatility), 1.0e-5)

    sqrt_t = sqrt(t)
    sigma_root_t = sigma * sqrt_t
    v2 = sigma * sigma

    r_d = -log(df) / t
    r_f = -log(dq) / t
    mu = r_d - r_f

    ln_s0_k = log(s0 / k)

    d1 = (ln_s0_k + (mu + 0.5 * v2) * t) / sigma_root_t
    d2 = (ln_s0_k + (mu - 0.5 * v2) * t) / sigma_root_t

    call_value = (
        s0 * dq * _norm_cdf(d1)
        - k * df * _norm_cdf(d2)
    )

    put_value = (
        k * df * _norm_cdf(-d2)
        - s0 * dq * _norm_cdf(-d1)
    )

    # Enum values currently used by FXBarrierTypes:
    # 1 DOWN_AND_OUT_CALL
    # 2 DOWN_AND_IN_CALL
    # 3 UP_AND_OUT_CALL
    # 4 UP_AND_IN_CALL
    # 5 UP_AND_OUT_PUT
    # 6 UP_AND_IN_PUT
    # 7 DOWN_AND_OUT_PUT
    # 8 DOWN_AND_IN_PUT

    if barrier_type == 1 and s0 <= h:
        return 0.0
    if barrier_type == 3 and s0 >= h:
        return 0.0
    if barrier_type == 5 and s0 >= h:
        return 0.0
    if barrier_type == 7 and s0 <= h:
        return 0.0

    if barrier_type == 2 and s0 <= h:
        return call_value
    if barrier_type == 4 and s0 >= h:
        return call_value
    if barrier_type == 6 and s0 >= h:
        return put_value
    if barrier_type == 8 and s0 <= h:
        return put_value

    # The existing expression:
    #
    # num_observations = t * num_obs_per_year
    # sqrt(t / num_observations)
    #
    # simplifies to sqrt(1 / num_obs_per_year).
    monitoring_adjustment = (
        0.5826 * sigma / sqrt(float(num_obs_per_year))
    )

    if barrier_type in (1, 2, 7, 8):
        h *= exp(-monitoring_adjustment)
    elif barrier_type in (3, 4, 5, 6):
        h *= exp(monitoring_adjustment)
    else:
        raise ValueError("Unknown barrier option type")

    ll = (mu + 0.5 * v2) / v2

    y = (
        log(h * h / (s0 * k)) / sigma_root_t
        + ll * sigma_root_t
    )

    x1 = (
        log(s0 / h) / sigma_root_t
        + ll * sigma_root_t
    )

    y1 = (
        log(h / s0) / sigma_root_t
        + ll * sigma_root_t
    )

    # (h / s0) ** (2 ll) and (h / s0) ** (2 ll - 2) only ever multiply a
    # normal CDF, so keep their logs and form each product in log space.
    log_h_over_s = log(h / s0)
    log_power_1 = 2.0 * ll * log_h_over_s
    log_power_2 = log_power_1 - 2.0 * log_h_over_s

    if barrier_type == 1:  # Down-and-out call
        if h >= k:
            return (
                s0 * dq * _norm_cdf(x1)
                - k * df * _norm_cdf(x1 - sigma_root_t)
                - s0 * dq * _power_times_cdf(log_power_1, y1)
                + k * df * _power_times_cdf(log_power_2, y1 - sigma_root_t)
            )

        call_in = (
            s0 * dq * _power_times_cdf(log_power_1, y)
            - k * df * _power_times_cdf(log_power_2, y - sigma_root_t)
        )
        return call_value - call_in

    if barrier_type == 2:  # Down-and-in call
        if h <= k:
            return (
                s0 * dq * _power_times_cdf(log_power_1, y)
                - k * df * _power_times_cdf(log_power_2, y - sigma_root_t)
            )

        call_out = (
            s0 * dq * _norm_cdf(x1)
            - k * df * _norm_cdf(x1 - sigma_root_t)
            - s0 * dq * _power_times_cdf(log_power_1, y1)
            + k * df * _power_times_cdf(log_power_2, y1 - sigma_root_t)
        )
        return call_value - call_out

    if barrier_type == 4:  # Up-and-in call
        if h >= k:
            return (
                s0 * dq * _norm_cdf(x1)
                - k * df * _norm_cdf(x1 - sigma_root_t)
                - s0 * dq
                * (
                    _power_times_cdf(log_power_1, -y)
                    - _power_times_cdf(log_power_1, -y1)
                )
                + k * df
                * (
                    _power_times_cdf(log_power_2, -y + sigma_root_t)
                    - _power_times_cdf(log_power_2, -y1 + sigma_root_t)
                )
            )

        return call_value

    if barrier_type == 3:  # Up-and-out call
        if h <= k:
            return 0.0

        call_in = (
            s0 * dq * _norm_cdf(x1)
            - k * df * _norm_cdf(x1 - sigma_root_t)
            - s0 * dq
            * (
                _power_times_cdf(log_power_1, -y)
                - _power_times_cdf(log_power_1, -y1)
            )
            + k * df
            * (
                _power_times_cdf(log_power_2, -y + sigma_root_t)
                - _power_times_cdf(log_power_2, -y1 + sigma_root_t)
            )
        )
        return call_value - call_in

    if barrier_type == 6:  # Up-and-in put
        if h > k:
            return (
                -s0 * dq * _power_times_cdf(log_power_1, -y)
                + k * df
                * _power_times_cdf(log_power_2, -y + sigma_root_t)
            )

        put_out = (
            -s0 * dq * _norm_cdf(-x1)
            + k * df * _norm_cdf(-x1 + sigma_root_t)
            + s0 * dq * _power_times_cdf(log_power_1, -y1)
            - k * df
            * _power_times_cdf(log_power_2, -y1 + sigma_root_t)
        )
        return put_value - put_out

    if barrier_type == 5:  # Up-and-out put
        if h >= k:
            put_in = (
                -s0 * dq * _power_times_cdf(log_power_1, -y)
                + k * df
                * _power_times_cdf(log_power_2, -y + sigma_root_t)
            )
            return put_value - put_in

        return (
            -s0 * dq * _norm_cdf(-x1)
            + k * df * _norm_cdf(-x1 + sigma_root_t)
            + s0 * dq * _power_times_cdf(log_power_1, -y1)
            - k * df
            * _power_times_cdf(log_power_2, -y1 + sigma_root_t)
        )

    if barrier_type == 7:  # Down-and-out put
        if h >= k:
            return 0.0

        put_in = (
            -s0 * dq * _norm_cdf(-x1)
            + k * df * _norm_cdf(-x1 + sigma_root_t)
            + s0 * dq
            * (
                _power_times_cdf(log_power_1, y)
                - _power_times_cdf(log_power_1, y1)
            )
            - k * df
            * (
                _power_times_cdf(log_power_2, y - sigma_root_t)
                - _power_times_cdf(log_power_2, y1 - sigma_root_t)
            )
        )
        return put_value - put_in

    if barrier_type == 8:  # Down-and-in put
        if h >= k:
            return put_value

        return (
            -s0 * dq * _norm_cdf(-x1)
            + k * df * _norm_cdf(-x1 + sigma_root_t)
            + s0 * dq
            * (
                _power_times_cdf(log_power_1, y)
                - _power_times_cdf(log_power_1, y1)
            )
            - k * df
            * (
                _power_times_cdf(log_power_2, y - sigma_root_t)
                - _power_times_cdf(log_power_2, y1 - sigma_root_t)
            )
        )

    raise ValueError("Unknown barrier option type")


@nb.njit(cache=True, parallel=True)
def _fx_barrier_price_array(
    spots: np.ndarray,
    k: float,
    h: float,
    t: float,
    df: float,
    dq: float,
    volatility: float,
    num_obs_per_year: int,
    barrier_type: int,
) -> np.ndarray:
    """Price a flattened array of spot values."""

    values = np.empty(spots.size, dtype=np.float64)

    for index in nb.prange(spots.size):
        values[index] = _fx_barrier_price_scalar(
            spots[index],
            k,
            h,
            t,
            df,
            dq,
            volatility,
            num_obs_per_year,
            barrier_type,
        )

    return values


def barrier_option_value(
    strike_fx_rate: float,
    barrier_level: float,
    time_to_expiry: float,
    spot_fx_rate,
    domestic_df: float,
    foreign_df: float,
    volatility: float,
    barrier_type: int,
    num_obs_per_year: int,
):
    """Price scalar or array-valued FX spots while preserving input shape."""

    spots = np.asarray(spot_fx_rate, dtype=np.float64)
    scalar_input = spots.ndim == 0

    if np.any(spots <= 0.0):
        raise ValueError("Spot FX rates must be positive")

    if strike_fx_rate <= 0.0:
        raise ValueError("Strike FX rate must be positive")

    if barrier_level <= 0.0:
        raise ValueError("Barrier level must be positive")

    if time_to_expiry <= 0.0:
        raise ValueError("Time to expiry must be positive")

    if num_obs_per_year <= 0:
        raise ValueError("num_obs_per_year must be positive")

    flat_spots = np.ascontiguousarray(spots.reshape(-1))

    flat_values = _fx_barrier_price_array(
        flat_spots,
        float(strike_fx_rate),
        float(barrier_level),
        float(time_to_expiry),
        float(domestic_df),
        float(foreign_df),
        float(volatility),
        int(num_obs_per_year),
        int(barrier_type),
    )

    if scalar_input:
        return float(flat_values[0])

    return flat_values.reshape(spots.shape)
