"""
Shared numerical helpers for beta-backed Pearson distributions.
"""

from __future__ import annotations

import math
import struct
import warnings
from collections.abc import Callable
from typing import Any, cast

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import betainc, betaincc, betaincinv, betaln, expit, log_expit


class BetaQuantilePrecisionWarning(RuntimeWarning):
    """A beta quantile cannot meet CDF round-trip tolerance in float64."""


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
    return bool(small_shape_hint or a < 0.25 or b < 0.25)


def _tail_series_threshold(a: float, b: float, small_shape_hint: bool = False) -> float:
    if not _is_small_shape(a, b, small_shape_hint):
        return 0.0
    return 1e-6


def beta_ppf_roundtrip_tolerance(q: float) -> float:
    if q < 1e-8 or q > 1.0 - 1e-8:
        return 1e-6
    if q < 1e-4 or q > 1.0 - 1e-4:
        return 1e-8
    return 1e-10


def beta_ppf_warning_threshold(q: float) -> float:
    return max(beta_ppf_roundtrip_tolerance(q), 1e-3)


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
    threshold = _tail_series_threshold(a, b, small_shape_hint)
    if threshold:
        if a < 0.25 and t < threshold and b * t < 0.01:
            return float(np.clip(_incbeta_series_small_x(a, b, t), 0.0, 1.0))
        one_minus_t = 1.0 - t
        if b < 0.25 and one_minus_t < threshold and a * one_minus_t < 0.01:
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
    threshold = _tail_series_threshold(a, b, small_shape_hint)
    one_minus_t = 1.0 - t
    if threshold and b < 0.25 and one_minus_t < threshold and a * one_minus_t < 0.01:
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

    mass, _ = quad(scaled_kernel, -math.inf, 0, epsabs=0, epsrel=2e-12)
    if log_odds > anchor:
        extra, _ = quad(scaled_kernel, 0, (log_odds - anchor) * rate, epsabs=0, epsrel=2e-12)
        mass += extra
    return float(peak - betaln(a, b) + math.log(mass) - math.log(rate))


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

    candidate = None
    try:
        candidate = float(betaincinv(a, b, q))
    except Exception:
        candidate = None

    if candidate is not None and _ppf_roundtrip_error(
        a, b, q, candidate, small_shape_hint=small_shape_hint
    ) <= beta_ppf_roundtrip_tolerance(q):
        return candidate

    tail_fallback = None
    try:
        if a < 0.25 and q < 0.5:
            tail_fallback = _ppf_left_tail_log_standardized(
                a, b, q, small_shape_hint=small_shape_hint
            )
        elif b < 0.25 and q > 0.5:
            tail_fallback = _ppf_right_tail_log_standardized(
                a, b, q, small_shape_hint=small_shape_hint
            )
    except Exception:
        tail_fallback = None

    if tail_fallback is not None and _ppf_roundtrip_error(
        a, b, q, tail_fallback, small_shape_hint=small_shape_hint
    ) <= beta_ppf_roundtrip_tolerance(q):
        return tail_fallback

    fallback = None
    try:
        fallback = _ppf_bracketed_standardized(a, b, q, small_shape_hint=small_shape_hint)
    except Exception as exc:
        if warn is not None:
            warn(f"q={q}, betaincinv={candidate}, tail_fallback={tail_fallback}, error={exc}")
        surviving = [
            value
            for value in (tail_fallback, candidate)
            if value is not None and np.isfinite(value)
        ]
        if not surviving:
            return float("nan")
        return float(
            np.clip(
                min(
                    surviving,
                    key=lambda value: _ppf_roundtrip_error(
                        a, b, q, value, small_shape_hint=small_shape_hint
                    ),
                ),
                0.0,
                1.0,
            )
        )

    candidates = []
    if candidate is not None and np.isfinite(candidate):
        candidates.append(candidate)
    if tail_fallback is not None and np.isfinite(tail_fallback):
        candidates.append(tail_fallback)
    if fallback is not None and np.isfinite(fallback):
        candidates.append(fallback)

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
        raise ValueError("Representable beta quantile search requires finite ordered support")
    lo, hi = ordered(lower), ordered(upper)
    while hi - lo > 1:
        middle = (lo + hi) // 2
        probability = cdf(physical(middle))
        if not math.isfinite(probability):
            raise ValueError("Nonfinite CDF in representable beta quantile search")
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
    if not np.isfinite(x):
        raise ValueError("Nonfinite mapped beta quantile")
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
    if mapped_error > beta_ppf_roundtrip_tolerance(q):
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
