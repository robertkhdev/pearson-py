"""Stable parts of log densities for concentrated beta and gamma laws."""

import math

import numpy as np
from scipy.special import gammaln


def log_ratio_minus_delta(delta, log_ratio):
    """Compute log(1+delta)-delta, with a supplied log ratio near -1."""
    # The Taylor remainder is O(delta**15). Only evaluate the polynomial
    # within the small interval even when passing mixed arrays.
    z = np.clip(delta, -0.05, 0.05)
    series = np.polynomial.polynomial.polyval(z, [(-1) ** (j + 1) / j for j in range(2, 15)])
    value = np.where(abs(delta) < 0.05, z * z * series, log_ratio - delta)
    return np.where(np.isposinf(delta), -np.inf, value)


def stirling_residual(x):
    """Log gamma minus the leading Stirling term, stable for large x."""
    inv = 1 / np.maximum(x, 16.0)
    t = inv * inv
    series = inv * (1 / 12 - t * (1 / 360 - t * (1 / 1260 - t * (1 / 1680 - t / 1188))))
    if np.all(x >= 16):
        return series
    small = np.minimum(x, 16.0)
    exact = gammaln(small) - (small - 0.5) * np.log(small) + small - 0.5 * math.log(2 * math.pi)
    return np.where(x < 16, exact, series)


def concentrated_beta_logpdf(a, b, t, width):
    """Combine the beta normalizer and the two powers before rounding.

    If u=a/(a+b), v=1-u and z=t-u, the linear terms in
    a*log(1+z/u)+b*log(1-z/v) cancel exactly. Remove them analytically.
    """
    total = a + b
    u, v = a / total, b / total
    z = t - u
    left = z / u
    right = -z / v
    log_left = np.where(abs(left) < 0.5, np.log1p(left), np.log(t) - np.log(u))
    log_right = np.where(abs(right) < 0.5, np.log1p(right), np.log1p(-t) - np.log(v))
    return (
        a * log_ratio_minus_delta(left, log_left)
        + b * log_ratio_minus_delta(right, log_right)
        + 0.5 * (np.log(a) + np.log(b) - np.log(total) - math.log(2 * math.pi))
        - np.log(t)
        - np.log1p(-t)
        - np.log(width)
        + stirling_residual(total)
        - stirling_residual(a)
        - stirling_residual(b)
    )


def log1pmx(x):
    """log(1+x) - x without subtracting nearly equal numbers."""
    if abs(x) >= 0.01:
        return math.log1p(x) - x
    p = -1 / 10
    for n in range(9, 1, -1):
        p = (-1 if n % 2 == 0 else 1) / n + x * p
    return x * x * p
