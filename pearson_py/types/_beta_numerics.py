"""
Shared numerical helpers for beta-backed Pearson distributions.
"""

from __future__ import annotations

import math
import struct
import warnings
from collections.abc import Callable
from fractions import Fraction
from typing import Any, cast

import numpy as np
from scipy import stats
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import betainc, betaincc, betainccinv, betaincinv, betaln, expit, log_expit

from ..core._quadrature import checked_quad
from ..exceptions import BetaQuantilePrecisionWarning, ConvergenceError, PrecisionError
from ._density import concentrated_beta_logpdf, log1pmx, stirling_residual

_SERIES_SHAPE = 0.25
_SERIES_DISTANCE = 1e-6
_SERIES_PRODUCT = 0.01
_INVERSE_ATOL = 1e-10
_INVERSE_RTOL = 1e-9


# When both shapes are large, an incomplete beta call can give even a
# plausible-looking but inaccurate probability. Evaluate the integral directly.
_CONCENTRATED = 1e6


def _beta_coordinate(x, lo, width, hi, center):
    """Recover the exact displacement of a physical coordinate from the beta mean."""
    # Retain the displacement from a/(a+b) before dividing or translating.
    # In particular, (x+1)/2 can round to 1/2 while x is many ulps from zero.
    if math.isfinite(center):
        t = Fraction(1, 2) + (Fraction(x) - Fraction(center)) / Fraction(width)
    else:
        t = (Fraction(x) - Fraction(lo)) / Fraction(width)
    if t >= 1:
        t = 1 - (Fraction(hi) - Fraction(x)) / Fraction(width)
    if not 0 < t < 1:
        raise PrecisionError("Interior beta coordinate cannot be recovered")
    return t


def _beta_log_kernel(a, b, t, slope):
    """Return log(t**a * (1-t)**b / B(a,b)) on the lower side of the mean."""
    # The normalized log density in log odds is a log(t) + b log(1-t)
    # minus log B(a,b). Remove the cancelling linear terms analytically.
    s = float(slope)
    total = a + b
    log_total = math.log(max(a, b)) + math.log1p(min(a, b) / max(a, b))
    if s < 0.5 * a:
        left = log1pmx(-s / a)
    else:
        log_t = math.log(t.numerator) - math.log(t.denominator)
        left = log_t + log_total - math.log(a) + s / a
    return (
        a * left
        + b * log1pmx(s / b)
        + 0.5 * (math.log(a) + math.log(b) - log_total - math.log(2 * math.pi))
        + float(stirling_residual(total) - stirling_residual(a) - stirling_residual(b))
    )


def _concentrated_log_density(a, b, x, lo, width, hi, center):
    t = _beta_coordinate(x, lo, width, hi, center)
    slope = Fraction(a) * (1 - t) - Fraction(b) * t
    if slope < 0:
        a, b, t, slope = b, a, 1 - t, -slope
    kernel = _beta_log_kernel(a, b, t, slope)
    return kernel - math.log(float(t)) - math.log(float(1 - t)) - math.log(width)


def _scaled_beta_tail(a, b, t, survival, logarithmic):
    """Scale the integral on the near side of the mean by its boundary density."""
    slope = Fraction(a) * (1 - t) - Fraction(b) * t
    if slope == 0 and a == b:
        return -math.log(2) if logarithmic else 0.5
    if slope < 0:
        a, b, t, slope, survival = b, a, 1 - t, -slope, not survival
    s = float(slope)
    peak = _beta_log_kernel(a, b, t, slope)
    # Integrate from t downwards with step t(1-t)/rate. The linear
    # coefficient is exactly -s/rate, including when t equals the mean.
    p, r = float(t), float(1 - t)
    rate = max(s, math.hypot(math.sqrt(a) * r, math.sqrt(b) * p))

    def density(u):
        dl, dr = -r * (u / rate), p * (u / rate)
        if dl <= -1:
            return 0.0
        return math.exp(
            -(s / rate) * u + a * log1pmx(dl) + b * log1pmx(dr) - math.log1p(dl) - math.log1p(dr)
        )

    mass = checked_quad(
        quad, density, 0, math.inf, context="Concentrated beta", epsabs=0, epsrel=2e-12
    )
    if mass <= 0:
        raise ConvergenceError("Concentrated beta integration returned no mass")
    log_mass = peak + math.log(mass) - math.log(rate)
    if not log_mass < 0:
        raise ConvergenceError("Invalid concentrated beta integral")
    if survival:
        return math.log1p(-math.exp(log_mass)) if logarithmic else -math.expm1(log_mass)
    return log_mass if logarithmic else math.exp(log_mass)


def _incbeta_series_small_x(a: float, b: float, x: float, terms: int = 8) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = a * math.log(x) - math.log(a) - float(betaln(a, b))
    front = math.exp(log_front)
    term = 1.0
    series = 1.0
    for n in range(1, terms):
        term *= (a + n - 1.0) * (1.0 - b + n - 1.0) / ((a + n) * n) * x
        series += term
    return front * series


def _is_small_shape(a: float, b: float, small_shape_hint: bool = False) -> bool:
    return bool(small_shape_hint or a < _SERIES_SHAPE or b < _SERIES_SHAPE)


def _tail_series_threshold(a: float, b: float, small_shape_hint: bool = False) -> float:
    if not _is_small_shape(a, b, small_shape_hint):
        return 0.0
    return _SERIES_DISTANCE


def beta_ppf_roundtrip_tolerance(q: float) -> float:
    if q < 1e-8 or q > 1.0 - 1e-8:
        return 1e-6
    if q < 1e-4 or q > 1.0 - 1e-4:
        return 1e-8
    return 1e-10


def beta_ppf_warning_threshold(q: float) -> float:
    return min(1e-10, 1e-6 * min(q, 1.0 - q))


def warn_unstable_beta_evaluation(owner: Any, context: str, detail: str) -> None:
    if getattr(owner, "_unstable_eval_warned", False):
        return
    warnings.warn(
        f"{context} could not meet requested beta quantile precision ({detail})",
        BetaQuantilePrecisionWarning,
        stacklevel=2,
    )
    try:
        owner._unstable_eval_warned = True
    except AttributeError:
        # Owners without writable attributes simply warn on every call.
        pass


def finite_support_standardized_coordinate(x: float, loc: float, scale: float) -> float:
    """Map a finite-support value to [0, 1], preserving exact endpoint semantics."""
    loc = float(loc)
    scale = float(scale)
    value = float(x)
    upper = loc + scale
    if value <= loc:
        return 0.0
    if value >= upper:
        return 1.0
    coordinate = float((value - loc) / scale)
    if coordinate <= 0.0:
        return float(np.nextafter(0.0, 1.0))
    if coordinate >= 1.0:
        return float(np.nextafter(1.0, 0.0))
    return coordinate


def stable_beta_cdf_standardized(
    a: float,
    b: float,
    t: float,
    *,
    small_shape_hint: bool = False,
) -> float:
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    if min(a, b) >= _CONCENTRATED:
        return _scaled_beta_tail(a, b, Fraction(t), False, False)
    threshold = _tail_series_threshold(a, b, small_shape_hint)
    if threshold:
        if a < _SERIES_SHAPE and t < threshold and b * t < _SERIES_PRODUCT:
            return float(np.clip(_incbeta_series_small_x(a, b, t), 0.0, 1.0))
        one_minus_t = 1.0 - t
        if b < _SERIES_SHAPE and one_minus_t < threshold and a * one_minus_t < _SERIES_PRODUCT:
            tail = _incbeta_series_small_x(b, a, one_minus_t)
            return float(np.clip(1.0 - tail, 0.0, 1.0))
    return float(betainc(a, b, t))


def stable_beta_sf_standardized(
    a: float,
    b: float,
    t: float,
    *,
    small_shape_hint: bool = False,
) -> float:
    if t <= 0.0:
        return 1.0
    if t >= 1.0:
        return 0.0
    if min(a, b) >= _CONCENTRATED:
        return _scaled_beta_tail(a, b, Fraction(t), True, False)
    threshold = _tail_series_threshold(a, b, small_shape_hint)
    one_minus_t = 1.0 - t
    if (
        threshold
        and b < _SERIES_SHAPE
        and one_minus_t < threshold
        and a * one_minus_t < _SERIES_PRODUCT
    ):
        return float(np.clip(_incbeta_series_small_x(b, a, one_minus_t), 0.0, 1.0))
    return float(np.clip(betaincc(a, b, t), 0.0, 1.0))


def _log_beta_lower_tail(a: float, b: float, log_odds: float) -> float:
    """Integrate an underflowed beta tail in log-odds coordinates.

    Its unnormalized log density is a*log(t) + b*log(1-t). Factor out
    the maximum on the integration interval and scale to its local width.
    """

    def log_kernel(z):
        return a * log_expit(z) + b * log_expit(-z)

    mode = math.log(a) - math.log(b)
    anchor = min(mode, log_odds)
    peak = log_kernel(anchor)
    left, right = expit(anchor), expit(-anchor)
    curvature = (a * right) * left + (b * left) * right
    slope = max(0.0, a * right - b * left)
    rate = min(a, max(slope, math.sqrt(curvature)))

    def scaled_kernel(u):
        return math.exp(min(0.0, log_kernel(anchor + u / rate) - peak))

    def integrate(lower, upper):
        return checked_quad(
            quad, scaled_kernel, lower, upper, context="Beta log-tail", epsabs=0, epsrel=2e-12
        )

    if not math.isfinite(rate) or rate <= 0:
        raise ConvergenceError("Beta log-tail cannot resolve its decay rate")
    mass = integrate(-math.inf, 0)
    if log_odds > anchor:
        mass += integrate(0, (log_odds - anchor) * rate)
    if not math.isfinite(mass) or mass <= 0:
        raise ConvergenceError("Beta log-tail integration returned no resolved mass")
    return float(peak - betaln(a, b) + math.log(mass) - math.log(rate))


def physical_beta_density(a, b, x, lower, width, upper, *, center=math.nan, logarithmic=False):
    """Evaluate from the nearer endpoint, including one-sided density limits."""
    a, b, x, lower, width, upper = np.broadcast_arrays(
        *[np.asarray(v, dtype=float) for v in (a, b, x, lower, width, upper)]
    )
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        left, right = x - lower, upper - x
        alpha = np.where(left <= right, a, b)
        beta = np.where(left <= right, b, a)
        distance = np.minimum(left, right)
        # A tiny negative distance can round to -0.0 on division.
        t = np.where(distance < 0, -1.0, distance / width)
        valid = (width > 0) & (a > 0) & (b > 0)
        concentrated = (
            valid
            & (np.maximum(alpha, beta) >= 1e5)
            & (t >= np.finfo(float).tiny)
            & (t < 1)
            & np.isfinite(alpha + beta)
        )

        def concentrated_values():
            # For very concentrated laws use the same exact displacement as
            # the CDF, including when the interval endpoints were rounded.
            sharp = (np.minimum(alpha, beta) >= _CONCENTRATED) & concentrated
            values = np.empty_like(t)
            if np.any(sharp):
                centers = np.broadcast_to(center, x.shape)
                values[sharp] = np.vectorize(_concentrated_log_density, otypes=[float])(
                    *(v[sharp] for v in (a, b, x, lower, width, upper, centers))
                )
            mask = concentrated & ~sharp
            if np.any(mask):
                values[mask] = concentrated_beta_logpdf(
                    alpha[mask], beta[mask], t[mask], width[mask]
                )
            return values[concentrated]

        if t.size and np.all(concentrated):
            log_density = concentrated_values().reshape(t.shape)
            return (log_density if logarithmic else np.exp(log_density))[()]
        # Even the smaller coordinate can underflow in a wide interval.
        tiny = (t < np.finfo(float).tiny) & (distance > 0)
        if not logarithmic:
            density = stats.beta.pdf(t, alpha, beta) / width
            retry = (
                concentrated | tiny | (((density == 0) | ~np.isfinite(density)) & (distance > 0))
            )
            if not np.any(retry):
                return np.where(valid, density, np.nan)[()]
        log_density = stats.beta.logpdf(t, alpha, beta) - np.log(width)
        if np.any(tiny):
            log_density = np.where(
                tiny,
                (alpha - 1) * (np.log(distance) - np.log(width))
                + (beta - 1) * np.log1p(-t)
                - betaln(alpha, beta)
                - np.log(width),
                log_density,
            )
        if np.any(concentrated):
            log_density = np.asarray(log_density)
            log_density[concentrated] = concentrated_values()
        result = log_density if logarithmic else np.where(retry, np.exp(log_density), density)
        return np.where(valid, result, np.nan)[()]


def physical_beta_probabilities(
    a, b, x, lower, width, upper, *, center=math.nan, survival=False, logarithmic=False
):
    """Evaluate ordinary lanes in bulk and resolve exceptional tails individually."""
    if all(np.ndim(v) == 0 for v in (x, a, b, lower, width, upper)):
        if not (a > 0 and b > 0 and width > 0 and np.isfinite(width)):
            return math.nan
        return physical_beta_probability(
            float(a),
            float(b),
            x,
            lower,
            width,
            upper=float(upper),
            center=float(center),
            survival=survival,
            logarithmic=logarithmic,
        )
    a, b, x, lo, width, hi = np.broadcast_arrays(
        *[np.asarray(v, dtype=float) for v in (a, b, x, lower, width, upper)]
    )
    upper_tail = np.broadcast_to(survival, x.shape)
    centers = np.broadcast_to(center, x.shape)
    valid = (a > 0) & (b > 0) & (width > 0) & np.isfinite(width) & ~np.isnan(x)
    inside = valid & (x > lo) & (x < hi)
    # The nearer endpoint determines both the accurate physical distance
    # and the orientation of the incomplete beta integral.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        left = x - lo
        right = hi - x
        swap = left > right
        alpha, beta = np.where(swap, b, a), np.where(swap, a, b)
        t = np.minimum(left, right) / width
        complement = upper_tail ^ swap
        # Preserve the small-shape series and the scaled integral when the
        # standardized coordinate has vanished. These are rare in bulk use.
        special = inside & (
            (np.minimum(a, b) >= _CONCENTRATED)
            | (t <= 0)
            | (t >= 1)
            | ((t < _SERIES_DISTANCE) & (alpha < _SERIES_SHAPE) & (beta * t < _SERIES_PRODUCT))
        )
        ordinary = inside & ~special
        one = (x <= lo) == upper_tail
        out = np.where(valid, np.where(one, 1.0, 0.0), np.nan)
        betainc(alpha, beta, t, out=out, where=ordinary & ~complement)
        betaincc(alpha, beta, t, out=out, where=ordinary & complement)
        if not logarithmic:
            # A complementary kernel can round 1-t before evaluating the
            # arcsine law. Compute the larger mass from the smaller one.
            large = ordinary & complement & (out > 0.5)
            betainc(alpha, beta, t, out=out, where=large)
            np.subtract(1.0, out, out=out, where=large)
        if logarithmic:
            # Use the opposite tail in log1p for probabilities near one.
            special |= ordinary & (out < np.finfo(float).tiny)
            large = ordinary & (out > 0.5)
            opposite = np.zeros_like(out)
            betainc(alpha, beta, t, out=opposite, where=large & complement)
            betaincc(alpha, beta, t, out=opposite, where=large & ~complement)
            out = np.where(large, np.log1p(-opposite), np.log(out))
    for index in zip(*np.nonzero(special), strict=True):
        out[index] = physical_beta_probability(
            float(a[index]),
            float(b[index]),
            x[index],
            lo[index],
            width[index],
            upper=float(hi[index]),
            center=float(centers[index]),
            survival=bool(upper_tail[index]),
            logarithmic=logarithmic,
        )
    return out


def _beta_quantile_batch(a, b, q, lower, width, upper, center, survival, invert):
    """Check vector inverse proposals with the same probability budget as scalar inverses."""
    a, b, q, lo, width, hi, center = np.broadcast_arrays(
        *[np.asarray(v, dtype=float) for v in (a, b, q, lower, width, upper, center)]
    )
    valid = (a > 0) & (b > 0) & (width > 0) & np.isfinite(width) & (q >= 0) & (q <= 1)
    interior = valid & (q > 0) & (q < 1)
    right = survival ^ (q > 0.5)
    target = np.minimum(q, 1 - q)
    alpha, beta = np.where(right, b, a), np.where(right, a, b)
    distance = np.full_like(target, np.nan)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        betaincinv(
            alpha, beta, target, out=distance, where=interior & (np.minimum(a, b) < _CONCENTRATED)
        )
        far = interior & (distance > 0.5)
        # Recompute from the other endpoint instead of subtracting from 1.
        betainccinv(beta, alpha, target, out=distance, where=far)
        x = np.where(right ^ far, hi - width * distance, lo + width * distance)
    x = np.where(valid & (q == 0), hi if survival else lo, x)
    x = np.where(valid & (q == 1), lo if survival else hi, x)
    achieved = physical_beta_probabilities(a, b, x, lo, width, hi, survival=right)
    accepted = (
        (lo <= x)
        & (x <= hi)
        & (np.abs(achieved - target) <= np.minimum(_INVERSE_ATOL, _INVERSE_RTOL * target))
    )
    # A failed residual needs the scalar representability search and warning
    # with adjacent probabilities, in the original observation order.
    for index in zip(*np.nonzero(interior & ~accepted), strict=True):
        x[index] = invert(*(float(v[index]) for v in (a, b, q, lo, width, hi, center)))
    return x


def beta_quantile_point(a, b, q, lo, width, hi, *, center=math.nan, survival, extended):
    """Return the float projection, nearest side and unrounded unit offset."""
    if not (0 <= q <= 1 and a > 0 and b > 0 and width > 0 and math.isfinite(width)):
        return math.nan, False, math.nan
    if math.isnan(lo) or math.isnan(hi):
        return math.nan, False, math.nan
    right = survival != (q > 0.5)
    if q == 0 or q == 1:
        return (hi if right else lo), right, 0.0

    # The smaller probability need not refer to the closer endpoint.
    target = min(q, 1 - q)
    alpha, beta = (b, a) if right else (a, b)
    concentrated = min(a, b) >= _CONCENTRATED
    if concentrated and a == b and q == 0.5 and math.isfinite(center):
        return center, False, 0.5
    distance = math.nan if concentrated else betaincinv(alpha, beta, target)
    near_upper = right
    if distance > 0.5:
        near_upper = not right
        distance = betainccinv(beta, alpha, target)
    x = hi - width * distance if near_upper else lo + width * distance

    def tail(point):
        return physical_beta_probability(
            a, b, point, lo, width, upper=hi, center=center, survival=right
        )

    if lo <= x <= hi and abs(tail(x) - target) <= min(_INVERSE_ATOL, _INVERSE_RTOL * target):
        return x, near_upper, distance
    if right:
        x = -best_representable_quantile(target, -hi, -lo, lambda point: tail(-point))
    else:
        x = best_representable_quantile(target, lo, hi, tail)
    if concentrated and lo < x < hi:
        t = _beta_coordinate(x, lo, width, hi, center)
        near_upper = t > 0.5
        distance = float(1 - t if near_upper else t)
    # The extended path separately checks the retained coordinate against
    # the requested probability. Only the float projection loses this offset.
    error = abs(tail(x) - target)
    if not extended and error > beta_ppf_warning_threshold(q):
        toward_hi = (tail(x) < target) != right
        neighbor = math.nextafter(x, hi if toward_hi else lo)
        bracket = sorted([tail(x), tail(neighbor)])
        if q > 0.5:
            bracket = [1 - bracket[1], 1 - bracket[0]]
        warnings.warn(
            f"Beta quantile float64_resolution=between_adjacent_support_floats, "
            f"probability={q}, error={error}, probability_bracket={bracket}",
            BetaQuantilePrecisionWarning,
            stacklevel=5,
        )
    return x, near_upper, distance


def physical_beta_quantile(a, b, q, lower, width, upper, *, center=math.nan, survival=False):
    """Invert in physical coordinates using both distances and the smaller tail."""

    def invert(a, b, q, lo, width, hi, center):
        return beta_quantile_point(
            a, b, q, lo, width, hi, center=center, survival=survival, extended=False
        )[0]

    values = (a, b, q, lower, width, upper, center)
    if all(np.ndim(v) == 0 for v in values):
        return invert(*(float(v) for v in values))
    return _beta_quantile_batch(*values, survival, invert)


def physical_beta_probability(
    a: float,
    b: float,
    x: float,
    loc: float,
    width: float,
    *,
    survival: bool = False,
    small_shape_hint: bool = False,
    logarithmic: bool = False,
    upper: float | None = None,
    center: float = math.nan,
) -> float:
    """Evaluate a tail using the distance to the closest physical endpoint."""
    x, loc, width = float(x), float(loc), float(width)
    upper = loc + width if upper is None else upper
    if math.isnan(x):
        return math.nan
    if x <= loc or x >= upper:
        one = survival if x <= loc else not survival
        if logarithmic:
            return 0.0 if one else -math.inf
        return float(one)

    if min(a, b) >= _CONCENTRATED:
        t = _beta_coordinate(x, loc, width, upper, center)
        return _scaled_beta_tail(a, b, t, survival, logarithmic)
    left, right = x - loc, upper - x
    if left > right:
        left, right, a, b, survival = right, left, b, a, not survival
    t = left / width
    if t == 0.0:
        # The interior coordinate can underflow while its beta mass remains
        # representable, especially for an endpoint shape below one.
        log_mass = _log_beta_lower_tail(a, b, math.log(left) - math.log(right))
        if survival:
            complement = -math.expm1(log_mass)
            if not logarithmic:
                return complement
            if log_mass < -math.log(2):
                return math.log1p(-math.exp(log_mass))
            return math.log(complement) if complement else -math.inf
        return log_mass if logarithmic else math.exp(log_mass)
    direct = stable_beta_sf_standardized if survival else stable_beta_cdf_standardized
    probability = direct(a, b, t, small_shape_hint=small_shape_hint)
    if not logarithmic:
        if survival and probability > 0.5:
            return 1 - stable_beta_cdf_standardized(a, b, t, small_shape_hint=small_shape_hint)
        return probability
    if probability > 0.5:
        opposite = stable_beta_cdf_standardized if survival else stable_beta_sf_standardized
        return math.log1p(-opposite(a, b, t, small_shape_hint=small_shape_hint))
    if probability >= np.finfo(float).tiny:
        return math.log(probability)
    log_odds = math.log(left) - math.log(right)
    return (
        _log_beta_lower_tail(b, a, -log_odds) if survival else _log_beta_lower_tail(a, b, log_odds)
    )


def physical_beta_isf(
    a: float,
    b: float,
    q: float,
    loc: float,
    width: float,
    *,
    small_shape_hint: bool = False,
    warn: Callable[[str], None] | None = None,
) -> float:
    """Invert the physical survival probability without constructing 1-q."""
    q = float(q)
    if not 0 <= q <= 1:
        return math.nan
    upper = loc + width
    if q == 0:
        return upper
    if q == 1:
        return loc

    def sf(value):
        return physical_beta_probability(
            a, b, value, loc, width, survival=True, small_shape_hint=small_shape_hint
        )

    value = -best_representable_quantile(q, -upper, -loc, lambda point: sf(-point))
    error = abs(sf(value) - q)
    if error > beta_ppf_warning_threshold(q) and warn is not None:
        warn(
            f"q={q}, mapped_x={value}, mapped_error={error}, float64_resolution=between_adjacent_support_floats"
        )
    return value


def _ppf_roundtrip_error(
    a: float,
    b: float,
    q: float,
    t: float,
    *,
    small_shape_hint: bool = False,
) -> float:
    if not np.isfinite(t) or t < 0.0 or t > 1.0:
        return float("inf")
    q_back = stable_beta_cdf_standardized(a, b, float(t), small_shape_hint=small_shape_hint)
    if not np.isfinite(q_back):
        return float("inf")
    return abs(q_back - q)


def _tail_asymptotic_guess_standardized(q: float, a: float, b: float) -> float:
    open_lo = float(np.nextafter(0.0, 1.0))
    if q <= 0.0:
        return open_lo
    if q >= 1.0:
        return 0.5
    try:
        log_guess = (math.log(q) + math.log(a) + float(betaln(a, b))) / a
    except (ValueError, ZeroDivisionError, OverflowError):
        return open_lo
    if not np.isfinite(log_guess):
        return open_lo
    capped_log_guess = min(log_guess, math.log(0.5))
    guess = math.exp(capped_log_guess)
    return float(min(max(guess, open_lo), 0.5))


def _ppf_left_tail_log_standardized(
    a: float,
    b: float,
    q: float,
    *,
    small_shape_hint: bool = False,
) -> float:
    open_lo = float(np.nextafter(0.0, 1.0))

    def cdf_value(t: float) -> float:
        return stable_beta_cdf_standardized(a, b, t, small_shape_hint=small_shape_hint)

    if cdf_value(open_lo) >= q:
        return open_lo

    t_high = max(2.0 * open_lo, _tail_asymptotic_guess_standardized(q, a, b))
    t_high = min(max(t_high, 2.0 * open_lo), 0.5)
    f_high = cdf_value(t_high) - q
    while f_high < 0.0 and t_high < 0.5:
        t_high = min(0.5, t_high * 2.0)
        f_high = cdf_value(t_high) - q
    if f_high < 0.0:
        raise ValueError("Unable to bracket left-tail beta quantile in log domain")

    y_low = math.log(open_lo)
    y_high = math.log(t_high)
    root = cast(
        float,
        brentq(
            lambda y: cdf_value(math.exp(y)) - q,
            y_low,
            y_high,
            xtol=1e-14,
            rtol=8 * np.finfo(float).eps,
            maxiter=200,
            full_output=False,
        ),
    )
    return float(math.exp(root))


def _ppf_right_tail_log_standardized(
    a: float,
    b: float,
    q: float,
    *,
    small_shape_hint: bool = False,
) -> float:
    # Solve directly for the small complementary coordinate. Forming 1-u
    # inside an SF objective rounds all u below half an ulp to the endpoint.
    complement = _ppf_left_tail_log_standardized(b, a, 1.0 - q, small_shape_hint=small_shape_hint)
    return float(1.0 - complement)


def _ppf_bracketed_standardized(
    a: float,
    b: float,
    q: float,
    *,
    small_shape_hint: bool = False,
) -> float:
    def objective(t: float) -> float:
        return stable_beta_cdf_standardized(a, b, t, small_shape_hint=small_shape_hint) - q

    try:
        root = cast(
            float,
            brentq(
                objective,
                0.0,
                1.0,
                xtol=float(np.nextafter(0.0, 1.0)),
                rtol=4 * np.finfo(float).eps,
                maxiter=1200,
                full_output=False,
            ),
        )
        return float(root)
    except ValueError:
        interior_lo = np.nextafter(0.0, 1.0)
        interior_hi = np.nextafter(1.0, 0.0)
        f_lo = objective(interior_lo)
        f_hi = objective(interior_hi)
        if f_lo >= 0.0:
            return float(interior_lo)
        if f_hi <= 0.0:
            return float(interior_hi)
        raise


def stable_beta_ppf_standardized(
    a: float,
    b: float,
    q: float,
    *,
    small_shape_hint: bool = False,
    warn: Callable[[str], None] | None = None,
) -> float:
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0

    if min(a, b) >= _CONCENTRATED:
        return beta_quantile_point(a, b, q, 0.0, 1.0, 1.0, survival=False, extended=True)[0]
    candidate = None
    try:
        candidate = float(betaincinv(a, b, q))
    except (ValueError, RuntimeError, ArithmeticError):
        candidate = None

    if candidate is not None and _ppf_roundtrip_error(
        a, b, q, candidate, small_shape_hint=small_shape_hint
    ) <= beta_ppf_roundtrip_tolerance(q):
        return candidate

    tail_fallback = None
    try:
        if a < _SERIES_SHAPE and q < 0.5:
            tail_fallback = _ppf_left_tail_log_standardized(
                a, b, q, small_shape_hint=small_shape_hint
            )
        elif b < _SERIES_SHAPE and q > 0.5:
            tail_fallback = _ppf_right_tail_log_standardized(
                a, b, q, small_shape_hint=small_shape_hint
            )
    except (ValueError, RuntimeError, ArithmeticError):
        tail_fallback = None

    if tail_fallback is not None and _ppf_roundtrip_error(
        a, b, q, tail_fallback, small_shape_hint=small_shape_hint
    ) <= beta_ppf_roundtrip_tolerance(q):
        return tail_fallback

    fallback = None
    try:
        fallback = _ppf_bracketed_standardized(a, b, q, small_shape_hint=small_shape_hint)
    except (ValueError, RuntimeError, ArithmeticError) as exc:
        raise ConvergenceError(f"Beta quantile solver failed for q={q}") from exc

    candidates = []
    if candidate is not None and np.isfinite(candidate):
        candidates.append(candidate)
    if tail_fallback is not None and np.isfinite(tail_fallback):
        candidates.append(tail_fallback)
    if fallback is not None and np.isfinite(fallback):
        candidates.append(fallback)

    if not candidates:
        raise ConvergenceError(f"Beta quantile solver returned no finite result for q={q}")
    best = min(
        candidates,
        key=lambda value: _ppf_roundtrip_error(a, b, q, value, small_shape_hint=small_shape_hint),
    )
    best_error = _ppf_roundtrip_error(a, b, q, best, small_shape_hint=small_shape_hint)

    if best_error > beta_ppf_warning_threshold(q) and warn is not None:
        warn(
            f"q={q}, betaincinv={candidate}, tail_fallback={tail_fallback}, "
            f"fallback={fallback}, best_error={best_error}"
        )
    return float(best)


def stable_beta_isf_standardized(
    a: float,
    b: float,
    q: float,
    *,
    small_shape_hint: bool = False,
    warn: Callable[[str], None] | None = None,
) -> float:
    if q <= 0.0:
        return 1.0
    if q >= 1.0:
        return 0.0
    return float(
        1.0
        - stable_beta_ppf_standardized(
            b,
            a,
            q,
            small_shape_hint=small_shape_hint,
            warn=warn,
        )
    )


def best_representable_quantile(
    q: float, lower: float, upper: float, cdf: Callable[[float], float]
) -> float:
    """Choose the closer CDF value bracketing q on the finite float64 lattice.

    Ordered IEEE-754 bit patterns allow an exact search in at most 64 CDF
    evaluations, including intervals crossing zero and affine-coordinate
    plateaus. This certifies the best representable result for the supplied
    monotone CDF; no absolute x-space stopping tolerance truncates the search.
    """
    sign = 1 << 63
    mask = (1 << 64) - 1

    def ordered(value):
        bits = struct.unpack(">Q", struct.pack(">d", float(value)))[0]
        return (~bits & mask) if bits & sign else bits ^ sign

    def physical(bits):
        raw = bits ^ sign if bits & sign else ~bits & mask
        return struct.unpack(">d", struct.pack(">Q", raw))[0]

    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise PrecisionError("Representable beta quantile search requires finite ordered support")
    lo, hi = ordered(lower), ordered(upper)
    while hi - lo > 1:
        middle = (lo + hi) // 2
        probability = cdf(physical(middle))
        if not math.isfinite(probability):
            raise ConvergenceError("Nonfinite CDF in representable beta quantile search")
        if probability < q:
            lo = middle
        else:
            hi = middle
    return min((physical(lo), physical(hi)), key=lambda value: abs(cdf(value) - q))


def map_standardized_beta_quantile_to_support(
    a: float,
    b: float,
    q: float,
    t: float,
    loc: float,
    scale: float,
    *,
    small_shape_hint: bool = False,
    warn: Callable[[str], None] | None = None,
) -> float:
    x = float(loc + scale * t)
    if not (0.0 < q < 1.0):
        return x

    lower = loc
    upper = loc + scale
    if t > 0.5:
        x = float(upper - scale * betainccinv(b, a, q))
    if not np.isfinite(x):
        raise ConvergenceError("Nonfinite mapped beta quantile")
    # Affine rounding can move a good standardized inverse by one physical
    # ulp even when its residual already meets the ordinary tolerance.
    candidates = [lower, upper, x, float(np.nextafter(x, lower)), float(np.nextafter(x, upper))]
    x = min(
        (value for value in candidates if lower <= value <= upper),
        key=lambda value: abs(
            physical_beta_probability(a, b, value, loc, scale, small_shape_hint=small_shape_hint)
            - q
        ),
    )
    mapped_error = abs(
        physical_beta_probability(a, b, x, loc, scale, small_shape_hint=small_shape_hint) - q
    )
    if mapped_error > min(beta_ppf_roundtrip_tolerance(q), 1e-9 * min(q, 1 - q)):
        x = best_representable_quantile(
            q,
            lower,
            upper,
            lambda value: physical_beta_probability(
                a, b, value, loc, scale, small_shape_hint=small_shape_hint
            ),
        )

    mapped_t = finite_support_standardized_coordinate(x, loc, scale)
    mapped_error = abs(
        physical_beta_probability(a, b, x, loc, scale, small_shape_hint=small_shape_hint) - q
    )
    if mapped_error > beta_ppf_warning_threshold(q) and warn is not None:
        resolution_detail = ""
        if scale > 0 and np.isfinite(lower) and np.isfinite(upper):
            first_t = finite_support_standardized_coordinate(np.nextafter(lower, upper), loc, scale)
            last_t = finite_support_standardized_coordinate(np.nextafter(upper, lower), loc, scale)
            if t < first_t and mapped_t <= first_t:
                resolution_detail = (
                    f", float64_resolution=below_first_support_float, "
                    f"first_representable_standardized_quantile={first_t}"
                )
            elif (t > last_t and mapped_t >= last_t) or (t >= 1.0 and mapped_t >= 1.0):
                resolution_detail = (
                    f", float64_resolution=above_last_support_float, "
                    f"last_representable_standardized_quantile={last_t}"
                )
        if not resolution_detail:
            resolution_detail = ", float64_resolution=between_adjacent_support_floats"
        warn(
            f"q={q}, standardized_quantile={t}, mapped_x={x}, "
            f"mapped_standardized_quantile={mapped_t}, mapped_error={mapped_error}"
            f"{resolution_detail}"
        )
    return x
