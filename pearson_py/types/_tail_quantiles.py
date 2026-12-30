"""Tail inverses through beta log odds, before conversion to physical units."""

import math
from fractions import Fraction

import numpy as np
from scipy.optimize import brentq
from scipy.special import (
    betainc,
    betaincc,
    betainccinv,
    betaincinv,
    betaln,
    gammainccinv,
    gammaincinv,
    gammaln,
)

from ..exceptions import PrecisionError
from ._beta_numerics import _CONCENTRATED, _log_beta_lower_tail, _scaled_beta_tail


def _recover_log_odds(a, b, p):
    # Near zero, I_t(a,b) = t**a / (a B(a,b)) * (1 + O(a*(1+b)*t/(1+a))).
    # This also works when the inverse coordinate itself is below float64.
    log_p = math.log(p)
    log_t = (log_p + math.log(a) + float(betaln(a, b))) / a
    if log_t + math.log1p(b) < -36:
        return log_t

    if min(a, b) >= 16:
        # Measure displacement from the beta mean before rounding the odds.
        # A tiny probability can itself be subnormal, so solve in log mass.
        def scaled_residual(delta):
            factor = (
                1 + Fraction(math.expm1(delta)) if abs(delta) < 0.5 else Fraction(math.exp(delta))
            )
            odds = Fraction(a) * factor / Fraction(b)
            return _scaled_beta_tail(a, b, odds / (1 + odds), False, True) - log_p

        left = -1.0
        while scaled_residual(left) > 0:
            left *= 2
        delta = brentq(scaled_residual, left, 1.0, xtol=1e-20)
        return math.log(a / b) + delta

    def residual(z):
        return _log_beta_lower_tail(a, b, z) - log_p

    center = math.log(a) - math.log(b)
    step = 1.0
    for _ in range(64):
        if residual(center - step) <= 0 <= residual(center + step):
            return brentq(residual, center - step, center + step, xtol=1e-13)
        step *= 2
    raise PrecisionError("Cannot bracket the inverse beta log odds")


def _beta_log_odds(a, b, p):
    """Return log(t/(1-t)) for I_t(a,b)=p, where 0 < p <= 1/2."""
    a, b, p = np.broadcast_arrays(a, b, p)
    t = betaincinv(a, b, p)
    # Never subtract a rounded quantile near one. Invert the other
    # coordinate directly without rounding 1-p to one either.
    right = t > 0.5
    distance = np.array(t, copy=True)
    betainccinv(b, a, p, out=distance, where=right)
    recovered = np.empty_like(distance)
    betainc(a, b, distance, out=recovered, where=~right)
    betaincc(b, a, distance, out=recovered, where=right)
    odds = np.log(distance) - np.log1p(-distance)
    result = np.where(right, -odds, odds)
    retry = (
        (distance <= np.finfo(float).tiny)
        | (p < np.finfo(float).tiny)
        | ((np.minimum(a, b) >= 16) & (np.maximum(a, b) >= _CONCENTRATED))
        | ~np.isfinite(result)
        | ~np.isfinite(recovered)
        | (np.abs(recovered - p) > 2e-11 * p)
    )
    for i in np.flatnonzero(retry):
        result.flat[i] = _recover_log_odds(float(a.flat[i]), float(b.flat[i]), float(p.flat[i]))
    return result


def beta_prime_quantile(q, m, n, loc, scale, *, survival):
    """The reciprocal beta prime law swaps the two shapes."""
    with np.errstate(invalid="ignore", over="ignore", under="ignore", divide="ignore"):
        q, m, n, loc, scale = np.broadcast_arrays(
            *(np.asarray(v, dtype=float) for v in (q, m, n, loc, scale))
        )
        valid = (q >= 0) & (q <= 1) & (m > 0) & (n > 0) & (scale > 0)
        valid &= np.isfinite(m) & np.isfinite(n) & np.isfinite(scale) & np.isfinite(loc)
        upper = survival != (q > 0.5)
        p = np.minimum(q, 1 - q)
        result = np.where(valid, np.where(upper, np.inf, loc), np.nan)
        mask = valid & (p > 0)
        if np.any(mask):
            a = np.where(upper, n, m)[mask]
            b = np.where(upper, m, n)[mask]
            z = _beta_log_odds(a, b, p[mask])
            result[mask] = loc[mask] + np.exp(np.log(scale[mask]) + np.where(upper[mask], -z, z))
        return result[()]


def student_quantile(q, nu, loc, scale, *, survival):
    """Invert 2*P(T > |x|) = I_t(nu/2, 1/2), t = nu/(nu+x**2)."""
    with np.errstate(invalid="ignore", over="ignore", under="ignore", divide="ignore"):
        q, nu, loc, scale = np.broadcast_arrays(
            *(np.asarray(v, dtype=float) for v in (q, nu, loc, scale))
        )
        valid = (q >= 0) & (q <= 1) & (nu > 0) & (scale > 0)
        valid &= np.isfinite(nu) & np.isfinite(scale) & np.isfinite(loc)
        upper = survival != (q > 0.5)
        p = np.minimum(q, 1 - q)
        result = np.where(valid, np.where(upper, np.inf, -np.inf), np.nan)
        result[valid & (q == 0.5)] = loc[valid & (q == 0.5)]
        # Around the median invert the central mass instead of a CDF near one.
        for central in (False, True):
            mask = valid & (p > 0) & (p < 0.5) & ((p > 0.25) == central)
            if not np.any(mask):
                continue
            df = nu[mask]
            mass = 2 * p[mask]
            z = (
                -_beta_log_odds(0.5, df / 2, 1 - mass)
                if central
                else _beta_log_odds(df / 2, 0.5, mass)
            )
            magnitude = np.exp(np.log(scale[mask]) + 0.5 * (np.log(df) - z))
            result[mask] = loc[mask] + np.where(upper[mask], magnitude, -magnitude)
        return result[()]


def gamma_quantile(q, k, loc, scale, *, survival, inverse):
    """Apply scale before a tiny gamma coordinate can round to zero."""
    q, k, loc, scale = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (q, k, loc, scale))
    )
    with np.errstate(invalid="ignore", over="ignore", under="ignore", divide="ignore"):
        valid = (k > 0) & (scale > 0) & np.isfinite(k) & np.isfinite(scale) & np.isfinite(loc)
        solve = gammainccinv if survival != inverse else gammaincinv
        t = solve(k, q)
        gap = scale / t if inverse else scale * t
        tiny = valid & (q > 0) & (q < 1) & (t < np.finfo(float).tiny)
        if np.any(tiny):
            log_p = np.log1p(-q) if survival != inverse else np.log(q)
            log_t = (log_p + gammaln(k + 1)) / k
            gap = np.where(tiny, np.exp(np.log(scale) + (-log_t if inverse else log_t)), gap)
        return np.where(valid, loc + gap, np.nan)[()]
