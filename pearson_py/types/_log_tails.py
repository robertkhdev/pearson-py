"""Logarithmic tails for one-sided laws with physical location and scale."""

import math
from fractions import Fraction

import numpy as np
from scipy import stats
from scipy.integrate import quad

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


def one_sided_log_tail(x, shapes, loc, scale, *, survival):
    """Use a vector call for ordinary values and repair unresolved entries only."""
    gamma = len(shapes) == 1
    dist = stats.gamma if gamma else stats.betaprime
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
            retry |= interior & (np.minimum(*params) >= _CONCENTRATED)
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
        if gamma:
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
