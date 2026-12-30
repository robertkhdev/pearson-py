"""Stable probabilities in physical coordinates."""

import math
from fractions import Fraction

import numpy as np
from scipy import stats
from scipy.integrate import quad
from scipy.special import betaln, stdtr

from ..core._quadrature import checked_quad
from ..exceptions import ConvergenceError
from ._beta_numerics import _CONCENTRATED, _log_beta_lower_tail, _scaled_beta_tail
from ._density import log1pmx, stirling_residual


def _gamma_log_tail(k, z, log_z, survival):
    """Integrate the small gamma tail after factoring out the boundary density.

    In t = z (1 +/- u/r), r = |z-k|, the leading decay is exp(-u).
    Evaluate the remainder separately to keep it accurate for large k.
    """
    if z < 1e-16 and (not survival or z < np.finfo(float).tiny):
        # For tiny z the omitted correction in P(k,z) is at most z.
        # Integrating to zero instead is ill conditioned for k near one.
        log_mass = k * log_z - math.lgamma(1 + k)
        if not survival:
            return log_mass
        if log_mass < -math.log(2):
            return math.log1p(-math.exp(log_mass))
        return math.log(-math.expm1(log_mass))
    if math.isinf(z):
        return -math.inf if survival else 0.0
    if k == 1 and survival:
        return -z
    if k >= 16:
        delta = (z - k) / k
        deviance = log1pmx(delta) if delta > -0.5 else log_z - math.log(k) - delta
        front = (
            k * deviance + 0.5 * (math.log(k) - math.log(2 * math.pi)) - float(stirling_residual(k))
        )
    else:
        front = k * log_z - z - math.lgamma(k)
    rate = abs(z - k)
    if not rate or (z > k) != survival:
        raise ConvergenceError("Gamma tail has no resolved decay direction")

    def integrand(u):
        h = u / rate if survival else -u / rate
        if h <= -1 or math.isinf(h):
            return 0.0
        return math.exp(-u + k * log1pmx(h) - math.log1p(h))

    mass = checked_quad(
        quad, integrand, 0, math.inf, context="Gamma log-tail", epsabs=0, epsrel=2e-12
    )
    if mass <= 0:
        raise ConvergenceError("Gamma log-tail integral returned no mass")
    return front + math.log(mass) - math.log(rate)


def one_sided_log_tail(x, shapes, loc, scale, *, survival, inverse=False):
    """Use a vector call for ordinary values and repair unresolved entries only."""
    gamma = len(shapes) == 1
    dist = stats.invgamma if inverse else stats.gamma if gamma else stats.betaprime
    method = dist.logsf if survival else dist.logcdf
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        result = np.asarray(method(x, *shapes, loc=loc, scale=scale))
        x, loc, scale, *params = np.broadcast_arrays(
            *(np.asarray(v, dtype=float) for v in (x, loc, scale, *shapes))
        )
        z = (x - loc) / scale
        valid = (scale > 0) & np.isfinite(scale) & np.isfinite(loc)
        for shape in params:
            valid &= (shape > 0) & np.isfinite(shape)
        interior = valid & np.isfinite(x) & (x > loc)
        retry = interior & (
            (result < -700) | ~np.isfinite(result) | (z < np.finfo(float).tiny) | np.isinf(z)
        )
        if not gamma:
            retry |= interior & (np.minimum(*params) >= 16) & (np.maximum(*params) >= _CONCENTRATED)
        result = np.where(valid, result, np.nan)
    for i in np.flatnonzero(retry):
        value, origin, unit = float(x.flat[i]), float(loc.flat[i]), float(scale.flat[i])
        gap = value - origin
        t = float(z.flat[i])
        if math.isinf(gap):
            t = value / unit - origin / unit
            log_gap = math.log(value / 2 - origin / 2) + math.log(2)
        else:
            log_gap = math.log(gap)
        log_t = math.log(t) if np.finfo(float).tiny <= t < math.inf else log_gap - math.log(unit)
        a = float(params[0].flat[i])
        if inverse:
            # For X = loc + scale/G, the two tails swap. Form scale/gap
            # directly to avoid first rounding the standardized coordinate.
            reciprocal = unit / gap if math.isfinite(gap) else 1 / t
            if math.isinf(gap) and math.isfinite(t):
                answer = method(t, a)
                if answer < -700:
                    answer = _gamma_log_tail(a, reciprocal, -log_t, not survival)
            else:
                answer = _gamma_log_tail(a, reciprocal, -log_t, not survival)
        elif gamma:
            if math.isinf(gap) and math.isfinite(t):
                # The physical subtraction overflowed, but the ratio did not.
                answer = method(t, a)
                if answer < -700:
                    answer = _gamma_log_tail(a, t, log_t, survival)
            else:
                answer = _gamma_log_tail(a, t, log_t, survival)
        else:
            b = float(params[1].flat[i])
            # U/(1-U) has the beta prime law. log(t) is the beta log odds,
            # even if forming t or 1/(1+t) in binary64 would lose the tail.
            flip = log_t > math.log(a) - math.log(b)
            if (b if flip else a) >= 16:
                # Large powers amplify even a single ulp lost by subtracting
                # log kernels. Remove their common part before integration.
                distance = Fraction(value) - Fraction(origin)
                u = distance / (distance + Fraction(unit))
                answer = _scaled_beta_tail(a, b, u, survival, True)
            else:
                log_mass = (
                    _log_beta_lower_tail(b, a, -log_t)
                    if flip
                    else _log_beta_lower_tail(a, b, log_t)
                )
                if flip == survival:
                    answer = log_mass
                elif log_mass < -math.log(2):
                    answer = math.log1p(-math.exp(log_mass))
                else:
                    answer = math.log(-math.expm1(log_mass))
        result.flat[i] = answer
    return result[()]


def student_tail(x, nu, loc, scale, *, survival, logarithmic):
    """Evaluate the smaller Student tail directly, including beyond x**2 overflow."""

    x, nu, loc, scale = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (x, nu, loc, scale))
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        valid = (nu > 0) & (scale > 0) & np.isfinite(nu) & np.isfinite(loc) & np.isfinite(scale)
        z = np.abs((x - loc) / scale)
        small = stdtr(nu, -z)
        complement = survival != (x >= loc)
        if logarithmic:
            out = np.where(complement, np.log1p(-small), np.log(small))
        else:
            out = np.where(complement, 1 - small, small)
        out = np.where(valid, out, np.nan)
        retry = valid & np.isfinite(x) & ((z > 1e150) | (small < 1e-300) | ~np.isfinite(small))
    for i in np.flatnonzero(retry):
        df = float(nu.flat[i])
        value, origin, unit = float(x.flat[i]), float(loc.flat[i]), float(scale.flat[i])
        gap = abs(value - origin)
        log_gap = (
            math.log(gap)
            if math.isfinite(gap)
            else math.log(abs(value / 2 - origin / 2)) + math.log(2)
        )
        # Beta log odds are log(nu/x**2). A leading power is sufficient
        # when the first correction, of order nu*t, is negligible.
        a = df / 2
        odds = math.log(df) - 2 * (log_gap - math.log(unit))
        if odds + math.log1p(a) < -36:
            log_mass = a * odds - math.log(a) - float(betaln(a, 0.5))
        else:
            log_mass = _log_beta_lower_tail(a, 0.5, odds)
        log_mass -= math.log(2)
        if logarithmic:
            out.flat[i] = math.log1p(-math.exp(log_mass)) if complement.flat[i] else log_mass
        else:
            out.flat[i] = -math.expm1(log_mass) if complement.flat[i] else math.exp(log_mass)
    return out[()]


def lomax_tail(x, m, loc, scale, *, survival, logarithmic):
    """Lomax survival is (1 + (x-loc)/scale)**(-m)."""
    x, m, loc, scale = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (x, m, loc, scale))
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        valid = (m > 1) & (scale > 0) & np.isfinite(m) & np.isfinite(loc) & np.isfinite(scale)
        gap = x - loc
        log_gap = np.where(np.isposinf(gap), np.log(x / 2 - loc / 2) + math.log(2), np.log(gap))
        z = log_gap - np.log(scale)
        ratio = gap / scale
        log_sf = -m * np.where(np.isposinf(ratio), np.logaddexp(0.0, z), np.log1p(ratio))
        log_sf = np.where(ratio < np.finfo(float).tiny, -np.exp(np.log(m) + z), log_sf)
        log_sf = np.where(x <= loc, 0.0, log_sf)
        if survival:
            result = log_sf if logarithmic else np.exp(log_sf)
        else:
            result = -np.expm1(log_sf)
            if logarithmic:
                result = np.where(log_sf < -math.log(2), np.log1p(-np.exp(log_sf)), np.log(result))
                result = np.where((x > loc) & (log_sf == 0), np.log(m) + z, result)
        return np.where(valid, result, np.nan)[()]
