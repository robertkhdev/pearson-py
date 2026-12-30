"""Bounded inverse probabilities represented as distances from support endpoints."""

import math
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.special import betainc, betaincc, betaln

from ..exceptions import PrecisionError

_Number: TypeAlias = float | NDArray[np.float64]
_Side: TypeAlias = Literal["lower", "upper", "invalid"] | NDArray[np.str_]
_TINY = np.finfo(float).tiny
_LOG_TINY = math.log(_TINY)


@dataclass(frozen=True, slots=True, eq=False)
class EndpointQuantile:
    """A bounded quantile with scalar or broadcast array fields.

    The coordinate is endpoint + distance on the lower side and endpoint -
    distance on the upper side. The log is the natural logarithm of the
    physical distance. A finite log distinguishes an underflowed distance
    from an exact endpoint. Only value is rounded to the physical x grid.
    """

    value: _Number
    endpoint: _Number
    side: _Side
    distance: _Number
    log_distance: _Number


def _log_normalizer(a, b):
    # log(a B(a,b)) in the leading term of I_t(a,b).
    if b == 1:
        return 0.0
    return math.log(a) + float(betaln(a, b))


def _tail(a, b, width, distance, log_distance, complement):
    """Evaluate either tail directly, using shapes ordered from the near side."""
    if log_distance == -math.inf:
        return float(complement)
    t = distance / width
    if distance < _TINY or t < _TINY:
        log_t = log_distance - math.log(width)
        if log_t < _LOG_TINY and math.log(b) + log_t < -36:
            # I_t = t**a / (a B(a,b)) * (1 + O(b*t + t)).
            # The omitted correction here is below float64 resolution.
            log_mass = a * log_t - _log_normalizer(a, b)
            return -math.expm1(log_mass) if complement else math.exp(log_mass)
        t = math.exp(log_t)
    from ..types._beta_numerics import _CONCENTRATED, physical_beta_probability

    if min(a, b) >= _CONCENTRATED:
        return physical_beta_probability(a, b, distance, 0.0, width, survival=complement)
    # Some complementary beta evaluations round 1-t to one internally
    # (e.g. the arcsine law). Always derive the larger tail from the smaller.
    mass = float(betainc(a, b, t))
    if mass <= 0.5:
        return 1 - mass if complement else mass
    other = float(betaincc(a, b, t))
    return other if complement else 1 - other


def _invert(a, b, lo, width, hi, q, center, *, survival):
    from ..types._beta_numerics import beta_ppf_warning_threshold, beta_quantile_point

    if not 0 <= q <= 1:
        return math.nan, math.nan, "invalid", math.nan, math.nan
    value, upper, t = beta_quantile_point(
        a, b, q, lo, width, hi, center=center, survival=survival, extended=True
    )
    endpoint, side = (hi, "upper") if upper else (lo, "lower")
    if q == 0 or q == 1:
        return value, endpoint, side, 0.0, -math.inf

    if upper:
        a, b = b, a
    target = min(q, 1 - q)
    complement = upper != (survival != (q > 0.5))
    # Some inverse kernels clamp at the smallest normal float. Recover
    # log(t) before scaling, including when width*t is representable.
    if t <= _TINY:
        log_mass = math.log1p(-target) if complement else math.log(target)
        log_t = (log_mass + _log_normalizer(a, b)) / a
        if not math.isfinite(log_t) or math.log(b) + log_t >= -36 or log_t >= -36:
            raise PrecisionError("Cannot resolve the beta quantile in log distance")
        log_distance = math.log(width) + log_t
        distance = math.exp(log_distance)
    else:
        if not 0 < t <= 1:
            raise PrecisionError("Invalid inverse beta coordinate")
        distance = float(t) * width
        log_distance = math.log(width) + math.log(t)
    actual = _tail(a, b, width, distance, log_distance, complement)
    if not 0 <= actual <= 1 or abs(actual - target) > beta_ppf_warning_threshold(q):
        raise PrecisionError("Endpoint-relative beta inverse failed the probability check")
    return value, endpoint, side, distance, log_distance


def _evaluate(a, b, lo, width, hi, endpoint, side, distance, log_distance, *, survival):
    if side == "invalid":
        return math.nan
    upper = side == "upper"
    if side not in ("lower", "upper") or endpoint != (hi if upper else lo):
        raise ValueError("Quantile endpoint does not match the distribution support")
    if not 0 <= distance <= width or not log_distance <= math.log(width):
        raise ValueError("Invalid endpoint distance")
    if (log_distance == -math.inf and distance != 0) or (
        distance == 0 and log_distance > _LOG_TINY
    ):
        raise ValueError("Inconsistent endpoint distance and logarithm")
    if upper:
        a, b = b, a
    return _tail(a, b, width, distance, log_distance, upper != survival)


@dataclass(frozen=True)
class FrozenBetaQuantiles:
    """Endpoint operations on the frozen distribution's physical beta geometry."""

    geometry: tuple[Any, ...]
    center: Any = math.nan

    def _inverse(self, q, survival):
        def point(*args):
            return _invert(*map(float, args), survival=survival)

        args = (*self.geometry, q, self.center)
        if all(np.ndim(x) == 0 for x in args):
            return EndpointQuantile(*point(*args))
        fields = np.vectorize(point, otypes=[float, float, str, float, float])(*args)
        for field in fields:
            field.setflags(write=False)
        return EndpointQuantile(*fields)

    def ppf_extended(self, q):
        """Return the lower-tail quantile with its endpoint-relative coordinate."""
        return self._inverse(q, False)

    def isf_extended(self, q):
        """Return the upper-tail quantile without subtracting q from one."""
        return self._inverse(q, True)

    def _probability(self, x, survival):
        if not isinstance(x, EndpointQuantile):
            raise TypeError("Expected an EndpointQuantile")
        args = (*self.geometry, x.endpoint, x.side, x.distance, x.log_distance)

        def point(*values):
            return _evaluate(*values, survival=survival)

        if all(np.ndim(v) == 0 for v in args):
            return point(*(np.asarray(v).item() for v in args))
        return np.vectorize(point, otypes=[float])(*args)

    def cdf_extended(self, x):
        """Evaluate the CDF without adding the offset to the endpoint."""
        return self._probability(x, False)

    def sf_extended(self, x):
        """Evaluate the survival probability from the retained offset."""
        return self._probability(x, True)
