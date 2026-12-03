"""Reflection term shared by the Black-Scholes lookback option formulas."""

import numpy as np
from scipy.special import log_ndtr, ndtr

# Below this |w| = |2 b / v^2| the term is taken from its expansion around b = 0.
# The closed form divides by w, so as b -> 0 it loses accuracy in proportion to
# 1 / |w|, while the error of the expansion grows like w^2.
W_EXPANSION_LIMIT = 1.0e-6

INV_ROOT_2_PI = 1.0 / np.sqrt(2.0 * np.pi)


def lookback_reflection_term(
    log_s_over_x: float, d: float, b: float, v: float, t: float, phi: float
) -> float:
    """Return u * phi * (exp(b t) N(phi d) - (S/X)^(-w) N(phi (d - 2 b sqrt(t) / v)))
    with u = v^2 / (2 b) and w = 2 b / v^2. This is the term multiplied by S exp(-r t)
    in the continuous lookback formulas (Haug pages 142-143), where b = r - q is the
    cost of carry, X is the strike or the running extreme, and d is the d1 term
    computed with X. Use phi = 1 for the fixed strike call and the floating strike
    put, and phi = -1 for the fixed strike put and the floating strike call.

    The term has a finite limit as b -> 0, v sqrt(t) (n(d) + phi d N(phi d)), but the
    closed form divides by w. Both probabilities are therefore computed with the same
    exact normal CDF, and when |w| < W_EXPANSION_LIMIT the limit plus the first order
    term of the expansion in b is used instead."""

    sqrt_t = np.sqrt(t)
    w = 2.0 * b / (v * v)

    if abs(w) < W_EXPANSION_LIMIT:
        s = v * sqrt_t
        pdf = np.exp(-0.5 * d * d) * INV_ROOT_2_PI
        cdf = ndtr(phi * d)
        limit = s * (pdf + phi * d * cdf)
        slope = pdf * (s - d) - phi * cdf * (d * d - s * d + 1.0)
        return limit + b * t * slope

    # The power and the probability are combined in log space as either can
    # over- or underflow
    log_reflected = -w * log_s_over_x + log_ndtr(phi * (d - 2.0 * b * sqrt_t / v))
    return phi * (np.exp(b * t) * ndtr(phi * d) - np.exp(log_reflected)) / w
