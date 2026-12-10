"""Curve-fitted two-factor Gaussian short-rate model (G2++)."""

from math import erf, exp, expm1, isfinite, log, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from ..utils.error import FinError


def _b(speed, dt):
    """Integral of exp(-speed * u) from zero to dt, including the zero limit."""
    return -expm1(-speed * dt) / speed if speed else dt


def _mixed(a, b, t):
    """Integral of exp(-a*u) B(b,u) du. Two forms avoid a small divisor."""
    if (a + b) * t < 0.1:
        # Divided difference of B when both speeds are small. The nth
        # coefficient is the sum of z**j * w**(n-j) divided by (n+2)!.
        z, w = -a * t, -(a + b) * t
        coefficient = power = 1.0
        factorial = 2.0
        value = 0.5
        for n in range(1, 11):
            power *= w
            coefficient = z * coefficient + power
            factorial *= n + 2
            value += coefficient / factorial
        return t * t * value
    if b >= a:
        return (_b(a, t) - _b(a + b, t)) / b
    return (_b(a + b, t) - exp(-a * t) * _b(b, t)) / a


class G2PlusPlus:
    """Two correlated Ornstein-Uhlenbeck factors with deterministic curve fit.

    Under the pricing measure, dx = -a*x*dt + sigma*dW1 and
    dy = -b*y*dt + eta*dW2, with instantaneous correlation rho.
    The short rate is x+y+phi(t), with x(0)=y(0)=0; phi fits the supplied
    initial discount curve. Times are measured in years and the curve must
    provide discount factors through df_t(time). Zero mean reversion and
    perfectly correlated factors are supported.
    """

    def __init__(self, a: float, sigma: float, b: float, eta: float, rho: float):
        if not all(isfinite(v) for v in (a, sigma, b, eta, rho)):
            raise FinError("G2++ parameters must be finite.")
        if min(a, b, sigma, eta) < 0.0 or abs(rho) > 1.0:
            raise FinError("Expected nonnegative speeds and volatilities and |rho| <= 1.")
        self.a, self.sigma, self.b, self.eta, self.rho = a, sigma, b, eta, rho

    def _covariance(self, t):
        vx = self.sigma**2 * _b(2 * self.a, t)
        vy = self.eta**2 * _b(2 * self.b, t)
        cxy = self.rho * self.sigma * self.eta * _b(self.a + self.b, t)
        return vx, vy, cxy

    def transition_moments(self, dt: float, x: float = 0.0, y: float = 0.0):
        """Mean vector and covariance of the exact conditional Gaussian transition."""
        if not isfinite(dt) or dt < 0.0:
            raise FinError("Expected a nonnegative time interval.")
        vx, vy, cxy = self._covariance(dt)
        return (np.array([exp(-self.a * dt) * x, exp(-self.b * dt) * y]),
                np.array([[vx, cxy], [cxy, vy]]))

    def _bond_variance(self, t, bx, by):
        # Variance of bx*x(t)+by*y(t). Both factors can nearly cancel.
        u, v = self.sigma * bx, self.eta * by
        if self.a == self.b:
            return ((u - v)**2 + 2 * (1 + self.rho) * u * v) * _b(2 * self.a, t)
        vx, vy, cxy = self._covariance(t)
        diagonal = bx**2 * vx + by**2 * vy
        variance = diagonal + 2 * bx * by * cxy
        if variance >= 1e-7 * diagonal:
            return variance
        # Evaluate the sum of squares directly, including near rho=-1.
        # Scaling by the slower decay keeps the integration interval useful
        # when both factors mean-revert well before expiry.
        slow, fast = sorted(((self.a, u), (self.b, v)))
        rate, amp = slow
        delta, other = fast[0] - rate, fast[1]
        scale = max(rate, 1 / t)

        def integrand(s):
            z = s / scale
            residual = (amp - other) - other * expm1(-delta * z)
            return exp(-2 * rate * z) * (
                residual**2 + 2 * (1 + self.rho) * amp * other * exp(-delta * z)
            )

        return quad(integrand, 0, min(t * scale, 100), epsabs=0, epsrel=1e-10)[0] / scale

    @staticmethod
    def _times(t, maturity):
        if not (isfinite(t) and isfinite(maturity) and 0 <= t <= maturity):
            raise FinError("Expected 0 <= time <= bond maturity.")

    def zcb(self, t: float, maturity: float, x: float, y: float, discount_curve):
        """Price at time t of a unit zero-coupon bond, given both current factors."""
        self._times(t, maturity)
        if t == maturity:
            return 1.0
        a, b, s, e = self.a, self.b, self.sigma, self.eta
        bx, by = _b(a, maturity - t), _b(b, maturity - t)
        # Under the t-forward measure the factors' mean is minus their
        # covariance with the time integral of x+y. This enforces curve fit
        # without differentiating the curve or subtracting large variances.
        cross = self.rho * s * e
        cx = s*s * _mixed(a, a, t) + cross * _mixed(a, b, t)
        cy = e*e * _mixed(b, b, t) + cross * _mixed(b, a, t)
        adjustment = bx * (x + cx) + by * (y + cy) + self._bond_variance(t, bx, by) / 2
        return discount_curve.df_t(maturity) / discount_curve.df_t(t) * exp(-adjustment)

    def option_on_zcb(self, expiry: float, maturity: float, strike: float,
                      face_amount: float, discount_curve):
        """Time-zero European call and put prices; strike is a cash amount."""
        self._times(expiry, maturity)
        if not (isfinite(strike) and isfinite(face_amount) and strike >= 0 and face_amount > 0):
            raise FinError("Expected a nonnegative strike and positive face amount.")
        spot = face_amount * discount_curve.df_t(maturity)
        cash = strike * discount_curve.df_t(expiry)
        bx, by = _b(self.a, maturity - expiry), _b(self.b, maturity - expiry)
        vol = sqrt(self._bond_variance(expiry, bx, by))
        if not vol or not cash:
            return max(spot - cash, 0.0), max(cash - spot, 0.0)
        if spot == cash:
            atm = spot * erf(vol / (2 * sqrt(2)))
            return atm, atm
        d1 = log(spot / cash) / vol + vol / 2
        d2 = d1 - vol
        if spot < cash:
            call = spot * ndtr(d1) - cash * ndtr(d2)
            return call, call + (cash - spot)
        put = cash * ndtr(-d2) - spot * ndtr(-d1)
        return put + (spot - cash), put
