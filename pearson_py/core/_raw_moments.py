"""Physical Pearson moments from the quadratic Stein kernel.

For each family, (Q f)' = (h - d x) f with Q = a + b x + c x**2.
Integrating the derivative of x**r Q f gives

    (d - r c) E[X**(r+1)] = (h + r b) E[X**r] + r a E[X**(r-1)].

Coefficients are homogeneous. We clear their common binary denominator and
use integer arithmetic until the last division. This preserves cancellation
even for a near-normal law with an enormous shift on platforms where
longdouble offers no extra precision. No moment above the requested order
is needed.
"""

import math
import warnings
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from typing import Any

import numpy as np

from ..exceptions import PearsonPrecisionWarning, PrecisionError


def moment_order(value) -> int:
    try:
        if np.ndim(value) == 0 and int(value) == value and value >= 0:
            return int(value)
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError("Moment order must be a nonnegative integer")


def _kernel(kind, shapes, loc, scale):
    """Return a, b, c, h, d using the adapter's normalized shapes.

    Scale can be negative internally for the reflection of a one-sided law.
    For the bounded cases left and right retain their shape order.
    """
    if kind == "NORMAL":
        return scale**2, 0, 0, loc, 1
    if kind in {"I", "II", "VIII", "IX", "XII"}:
        if kind == "I":
            alpha, beta = shapes
            left, right = loc, loc + scale
        elif kind == "IX":
            alpha, beta = 1, shapes[0]
            left, right = loc - scale, loc
        else:
            if kind == "II":
                alpha = beta = shapes[0] + 1
                scale *= shapes[1]
            elif kind == "VIII":
                alpha = beta = shapes[0]
            else:
                alpha, beta = shapes
            left, right = loc - scale, loc + scale
        return -left * right, left + right, -1, beta * left + alpha * right, alpha + beta
    if kind in {"III", "X"}:
        k = shapes[0]
        if kind == "X":
            scale *= k
            k = 1
        return -scale * loc, scale, 0, loc + scale * k, 1
    if kind in {"IV", "VII"}:
        if kind == "IV":
            m, nu = shapes
            d = 2 * m - 2
            h = d * loc - nu * scale
            width_squared = scale**2
        else:
            d = shapes[0] - 1
            h = d * loc
            width_squared = shapes[0] * scale**2
        return loc**2 + width_squared, -2 * loc, 1, h, d
    if kind == "V":
        d = shapes[0] - 1
        return loc**2, -2 * loc, 1, d * loc + scale, d
    if kind in {"VI", "XI"}:
        m, n = shapes if kind == "VI" else (1, shapes[0])
        d = n - 1
        return loc * (loc - scale), scale - 2 * loc, 1, d * loc + scale * m, d
    raise ValueError(f"No Pearson moment kernel for {kind}")


def _divergent(kind, n, reflected):
    if n % 2 and kind in {"IV", "VII"}:
        return math.nan
    return -math.inf if n % 2 and reflected else math.inf


def _tail_limit(kind, skew, kurt):
    """Exclusive moment limit before rounding the fitted shape parameters."""
    if kind == "V":
        # The inverse gamma fit uses only skewness. Solve s*(y**2-1)=4*y
        # for y=sqrt(m-2) with extra precision around integer m.
        with localcontext(Context(prec=80)):
            gamma = Decimal.from_float(skew)
            return Fraction(2 + ((2 + (4 + gamma * gamma).sqrt()) / gamma) ** 2)
    if math.isinf(kurt):  # The upward neighbor of the largest float.
        return 4
    # Symmetric fits project small skewness to zero.
    s = Fraction(0 if kind == "VII" else skew)
    k = Fraction(kurt)
    c = 2 * k - 3 * s * s - 6
    return 3 + 2 * (k + 3) / c if c > 0 else math.inf


@lru_cache(maxsize=128)
def _input_boundary(kind: str, skew: float, kurt: float):
    """Find integer cutoffs reachable by moving each input one adjacent float.

    For IV and VI the cutoff increases with |skew| and decreases with
    kurtosis. For V it decreases with |skew|. For VII only kurtosis matters.
    """
    s = abs(skew)
    lo, hi = math.nextafter(s, 0.0), math.nextafter(s, math.inf)
    if kind == "V":
        lo, hi = hi, lo
    lower = _tail_limit(kind, lo, math.nextafter(kurt, math.inf))
    center = _tail_limit(kind, s, kurt)
    upper = _tail_limit(kind, hi, math.nextafter(kurt, 0.0))
    first = max(5, math.ceil(lower)) if lower != math.inf else math.inf
    return first, upper, center


def _near_pole_moment(targets, limit, n, reflect_about, symmetric):
    """Avoid cancellation in limit - n when shape recovery loses its low bits.

    Normalize the Pearson kernel so c=1. Matching the first three centered
    moments fixes a, b and d in terms of the exclusive cutoff. Translate the
    kernel to physical coordinates before running the same raw recurrence.
    """
    mean, var, skew, _ = targets
    mu, variance = Fraction(mean), Fraction(var)
    if reflect_about is not None:
        mu = 2 * Fraction(reflect_about) - mu
        skew = -skew
    if symmetric:
        skew = 0
    d = limit - 1
    b = Fraction(skew) * Fraction(math.sqrt(var)) * (limit - 3) / 2
    a = (limit - 2) * variance
    return _recurrence((a - b * mu + mu * mu, b - 2 * mu, 1, d * mu, d), n)


@dataclass
class FrozenMoments:
    """Moment methods for a validated frozen law, independent of the shared shape cache."""

    generator: Any
    args: tuple
    kwds: dict
    kind: str
    targets: tuple[float, float, float, float] | None = None

    def _boundary(self, order, strict):
        if not isinstance(strict, bool):
            raise ValueError("strict must be a boolean")
        if self.targets is None or (order is not None and order <= 4):
            return None
        first, upper, center = _input_boundary(self.kind, *self.targets[2:])
        if first > upper or first == math.inf:
            return center
        if order is None or first <= order <= upper:
            test = first if order is None else order
            if center != test:
                message = (
                    f"Moment order {test} lies within input rounding error of the "
                    "existence boundary. Treating it as nonfinite. Specify the shape "
                    "directly if the side of the boundary is known."
                )
                if strict:
                    raise PrecisionError(message)
                warnings.warn(message, PearsonPrecisionWarning, stacklevel=3)
        return first

    def moment(self, order, *, strict=False):
        """Return a raw moment, checking the input precision at a tail boundary."""
        return self.evaluate(order, strict=strict)

    def evaluate(self, order, *, strict, reflect_about=None):
        n = moment_order(order)
        boundary = self._boundary(n, strict)
        if boundary is not None:
            if n >= boundary:
                return _divergent(self.kind, n, reflect_about is not None)
            # Select the more accurate recurrence if subtraction would lose
            # half the significant bits. This never decides existence.
            if boundary - n < boundary * math.sqrt(math.ulp(1.0)):
                return _near_pole_moment(
                    self.targets, boundary, n, reflect_about, self.kind == "VII"
                )
        return self.generator._physical_moment(n, self.args, self.kwds, reflect_about=reflect_about)

    def _limits(self, order):
        shapes, loc, scale = self.generator._parse_args(*self.args, **self.kwds)

        def evaluate(*values):
            # Use the same exact shape coefficients as the moment recurrence.
            params = tuple(Fraction(float(x)) for x in values[2:])
            _, _, c, _, d = _kernel(self.kind, params, Fraction(0), Fraction(1))
            if order is not None:
                return c <= 0 or (order - 1) * c < d
            if c <= 0:
                return math.inf
            try:
                return float(1 + d / c)
            except OverflowError:
                return math.inf

        if all(np.ndim(x) == 0 for x in (loc, scale, *shapes)):
            return evaluate(loc, scale, *shapes)
        return np.vectorize(evaluate, otypes=[bool if order is not None else float])(
            loc, scale, *shapes
        )

    def moment_exists(self, order, *, strict=False):
        """Test whether the moment exists even if its value overflows float64."""
        n = moment_order(order)
        boundary = self._boundary(n, strict)
        if boundary is not None:
            return n < boundary
        return self._limits(n)

    def moment_existence_limit(self, *, strict=False):
        """Return the exclusive order limit or infinity for a light-tailed law."""
        boundary = self._boundary(None, strict)
        return float(boundary) if boundary is not None else self._limits(None)


def raw_moment(kind, shapes, loc, scale, order, *, reflect_about=None):
    """Evaluate a scalar law. The caller checks shape and affine domains."""
    n = moment_order(order)
    if n == 0:
        return 1.0
    location = Fraction(float(loc))
    factor = Fraction(float(scale))
    if reflect_about is not None:
        location = 2 * Fraction(float(reflect_about)) - location
        factor = -factor
    params = tuple(Fraction(float(x)) for x in shapes)
    coefficients = _kernel(kind, params, location, factor)
    _, _, c, _, d = coefficients
    # With quadratic tails the integration boundary term vanishes only for
    # n < 1 + d/c. Divergent odd moments of a two-sided law are undefined.
    if c > 0 and d <= (n - 1) * c:
        return _divergent(kind, n, factor < 0)
    return _recurrence(coefficients, n)


def _recurrence(coefficients, n):
    common = math.lcm(*(x.denominator for x in coefficients))
    a, b, c, h, d = (x.numerator * (common // x.denominator) for x in coefficients)
    if n % 2 and h == b == 0:
        return 0.0

    # Store successive numerators over the product of recurrence denominators.
    # The older numerator needs the last denominator to be on the same basis.
    older, current, denominator = 1, h, d
    for r in range(1, n):
        following = (h + r * b) * current + r * a * (d - (r - 1) * c) * older
        denominator *= d - r * c
        older, current = current, following
    try:
        return current / denominator
    except OverflowError:
        return -math.inf if current < 0 else math.inf
