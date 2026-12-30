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


def heavy_tail_density(x, shapes, loc, scale, *, inverse=False, lomax=False, logarithmic=False):
    """Log kernels for inverse gamma, beta prime and its Lomax special case."""
    from fractions import Fraction

    from scipy.special import betaln

    from ._beta_numerics import _CONCENTRATED, _beta_log_kernel

    x, loc, scale, *params = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (x, loc, scale, *shapes))
    )
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        valid = (scale > 0) & np.isfinite(scale) & np.isfinite(loc) & ~np.isnan(x)
        for shape in params:
            valid &= (shape > 0) & np.isfinite(shape)
        gap = x - loc
        log_gap = np.where(np.isposinf(gap), np.log(x / 2 - loc / 2) + math.log(2), np.log(gap))
        z = log_gap - np.log(scale)
        if inverse:
            (k,) = params
            reciprocal = np.where(np.isposinf(gap), np.exp(-z), scale / gap)
            value = -k * z - reciprocal - gammaln(k) - log_gap
            value = np.where(gap > 0, value, -np.inf)
        elif lomax:
            (m,) = params
            valid &= m > 1
            value = np.log(m) - np.log(scale) - (m + 1) * np.logaddexp(0.0, z)
            value = np.where(gap >= 0, value, -np.inf)
        else:
            a, b = params
            # The beta density in log odds has Jacobian 1/(x-loc).
            value = -a * np.logaddexp(0.0, -z) - b * np.logaddexp(0.0, z) - betaln(a, b) - log_gap
            endpoint = np.where(a == 1, np.log(b) - np.log(scale), np.where(a < 1, np.inf, -np.inf))
            value = np.where(gap == 0, endpoint, np.where(gap > 0, value, -np.inf))
            large = (
                valid
                & np.isfinite(x)
                & (gap > 0)
                & (np.minimum(a, b) >= 16)
                & (np.maximum(a, b) >= _CONCENTRATED)
            )
            for i in np.flatnonzero(large):
                distance = Fraction(float(x.flat[i])) - Fraction(float(loc.flat[i]))
                t = distance / (distance + Fraction(float(scale.flat[i])))
                left, right = float(a.flat[i]), float(b.flat[i])
                slope = Fraction(left) * (1 - t) - Fraction(right) * t
                if slope < 0:
                    left, right, t, slope = right, left, 1 - t, -slope
                value.flat[i] = _beta_log_kernel(left, right, t, slope) - log_gap.flat[i]
        value = np.where(valid, value, np.nan)
        return (value if logarithmic else np.exp(value))[()]
