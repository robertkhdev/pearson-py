"""Pearson Type IV with log-scaled normalization and monotone CDF quadrature."""

import functools
import math
import warnings
from itertools import pairwise
from typing import Any, ClassVar

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

from ..core._factory import PearsonType
from ..core._moments import pearson_coefficients_from_variance
from ..core._quadrature import checked_quad
from ..exceptions import ConvergenceError, PearsonPrecisionWarning, PrecisionError
from ._base import BasePearsonSpec

__all__ = ["Type4Spec"]
_UNSET = object()


def _log_cosh(value):
    """Evaluate log(cosh(value)) without forming an overflowing hyperbolic cosine."""
    absolute = abs(value)
    if absolute < 1.0:
        return 0.5 * math.log1p(math.sinh(value) ** 2)
    return absolute + math.log1p(math.exp(-2.0 * absolute)) - math.log(2.0)


def _angle(value):
    """Return atan(sinh(value)) without overflowing sinh."""
    return math.copysign(math.pi / 2.0 - 2.0 * math.atan(math.exp(-abs(value))), value)


def _log_complement(log_probability):
    """Compute log(1-exp(log_probability)) at both ends of the probability range."""
    if log_probability == 0:
        return -math.inf
    if log_probability < -math.log(2.0):
        return math.log1p(-math.exp(log_probability))
    return math.log(-math.expm1(log_probability))


def _product_ratio(left, right, denominator):
    """Evaluate a product/ratio without avoidable intermediate exponent loss."""
    if left == 0 or right == 0:
        return math.copysign(0.0, left * right)
    a, ae = math.frexp(left)
    b, be = math.frexp(right)
    c, ce = math.frexp(denominator)
    try:
        return math.ldexp(a * b / c, ae + be - ce)
    except OverflowError:
        return math.copysign(math.inf, left * math.copysign(1.0, right))


def _checked_quad(function, lower, upper, *, epsabs, epsrel, limit=200):
    """Reject failed quadrature instead of accepting its returned approximation."""
    return checked_quad(
        quad,
        function,
        lower,
        upper,
        context="Pearson Type IV",
        epsabs=epsabs,
        epsrel=epsrel,
        limit=limit,
    )


def _quantile_root(objective, lower, upper, **options):
    """Maintain a numerical failure category across SciPy root solvers."""
    try:
        root = brentq(objective, lower, upper, **options)
    except ConvergenceError:
        raise
    except (ValueError, RuntimeError, ArithmeticError) as exc:
        raise ConvergenceError(f"Pearson Type IV quantile failed on [{lower}, {upper}]") from exc
    if not math.isfinite(root):
        raise ConvergenceError("Pearson Type IV quantile solver returned a nonfinite root")
    return root


class _Type4Shape:
    """Integrate a Type IV shape in a centered, scaled asinh coordinate.

    Parameters
    ----------
    m, nu : float
        Finite Type IV shapes with m > 1/2.
    """

    def __init__(self, m, nu):
        """Normalize the proper law without exponentiating its absolute integral."""
        self.m, self.nu = m, nu
        self.power = 2.0 * m - 1.0
        if not math.isfinite(self.power):
            raise PrecisionError("Pearson Type IV shape exceeds the float64 coordinate range")
        ratio = -nu / self.power
        if math.isfinite(ratio):
            self.center = math.asinh(ratio)
        else:
            self.center = math.copysign(
                math.log(abs(nu)) - math.log(self.power) + math.log(2.0), -nu
            )
        self.width = 1.0 / min(math.sqrt(self.power), self.power)
        if self.center + self.width == self.center:
            raise PrecisionError(
                "Pearson Type IV shape width is below float64 coordinate resolution"
            )
        self.log_cosh_center = _log_cosh(self.center)
        self.angle_center = _angle(self.center)
        self.normalizer = self.integral(-math.inf, math.inf)
        if not math.isfinite(self.normalizer) or self.normalizer <= 0:
            raise ConvergenceError(
                "Unable to normalize Pearson Type IV in the scaled asinh coordinate"
            )
        self.log_coordinate_mass = math.log(self.width) + math.log(self.normalizer)
        self._solution = None
        self._solution_failed = False

    def log_relative(self, coordinate):
        """Return the shape log density relative to its coordinate-mode peak."""
        return self._log_relative_delta(coordinate - self.center)

    def _log_relative_delta(self, delta):
        """Preserve the quadratic mode behavior when the shape is concentrated."""
        if not math.isfinite(delta):
            return -math.inf
        if self.nu == 0:
            return -self.power * _log_cosh(delta)
        if abs(delta) < 1e-3:
            # L'(center+v) = -p [sinh(v)+tanh(center)(cosh(v)-1)] /
            #                         [cosh(v)+tanh(center)sinh(v)].
            # Integrating this smooth derivative cancels the linear terms
            # analytically. Three-point Gauss integration has O(delta**7)
            # absolute truncation error before multiplication by p.
            tangent = math.tanh(self.center)
            total = 0.0
            for node, weight in [
                (-0.7745966692414834, 5 / 9),
                (0.0, 8 / 9),
                (0.7745966692414834, 5 / 9),
            ]:
                value = 0.5 * delta * (node + 1.0)
                numerator = math.sinh(value) + tangent * 2.0 * math.sinh(0.5 * value) ** 2
                denominator = math.cosh(value) + tangent * math.sinh(value)
                total += weight * numerator / denominator
            return min(-self.power * (0.5 * delta) * total, 0.0)
        coordinate = self.center + delta
        absolute, center_absolute = abs(coordinate), abs(self.center)
        log_cosh_difference = (
            absolute
            - center_absolute
            + math.log1p(math.exp(-2.0 * absolute))
            - math.log1p(math.exp(-2.0 * center_absolute))
        )
        if coordinate * self.center >= 0:
            a, b = math.exp(-absolute), math.exp(-center_absolute)
            difference = center_absolute - absolute
            change = b * math.expm1(difference) if difference <= 0 else -a * math.expm1(-difference)
            orientation = self.center if coordinate == 0 else coordinate
            angle_difference = (
                -2.0 * math.copysign(1.0, orientation) * math.atan(change / (1.0 + a * b))
            )
        else:
            angle_difference = _angle(coordinate) - self.angle_center
        value = -self.power * log_cosh_difference - self.nu * angle_difference
        if not math.isfinite(value):
            return -math.inf
        return min(value, 0.0)

    def kernel(self, t):
        """Evaluate the centered kernel without rounding a tiny offset away."""
        return math.exp(self._log_relative_delta(self.width * t))

    def _splits(self, lower, upper):
        """Resolve the mode, both tails, and the angular transition."""
        points = {-12.0, -6.0, -3.0, 0.0, 3.0, 6.0, 12.0}
        if self.power < 0.25:
            # Near m=1/2 the exponential tails have width 1/power, while
            # atan(sinh(u)) still changes on a unit scale in u. Adaptive
            # integration can miss this entire region on the scaled grid.
            edge = math.log1p(abs(self.nu))
            for u in (0.0, 1.0, 4.0, 12.0, edge, edge + 8.0, edge + 40.0):
                for sign in (-1, 1):
                    points.add((sign * u - self.center) / self.width)
            # Resolve the short decay just inside a steep tail boundary.
            if lower >= 0 or upper <= 0:
                start, direction = (lower, 1) if lower >= 0 else (upper, -1)
                origin = self.center + self.width * start
                slope = abs(self.power * math.tanh(origin) + self.nu * math.exp(-_log_cosh(origin)))
                if slope > 1:
                    for n in (1, 4, 16, 64):
                        points.add(start + direction * (n / slope) / self.width)
        # The tail endpoint can coincide with a fixed split up to a few
        # rounding units. Do not send nearly empty intervals to QUADPACK.
        splits = [lower]
        for point in sorted(x for x in points if lower < x < upper):
            gap = 32 * math.ulp(point)
            if point - splits[-1] > gap and upper - point > gap:
                splits.append(point)
        return [*splits, upper]

    def integral(self, lower, upper):
        """Integrate the scaled positive kernel with mode and tail subdivisions."""
        splits = self._splits(lower, upper)
        absolute_tolerance = 0.0 if lower >= 0 or upper <= 0 else 2e-13
        return sum(
            _checked_quad(self.kernel, a, b, epsabs=absolute_tolerance, epsrel=2e-12)
            for a, b in pairwise(splits)
        )

    def probability(self, t, survival=False):
        """Integrate a real tail, preserving small survival probabilities."""
        if math.isnan(t):
            return math.nan
        if math.isinf(t):
            return float((t < 0) if survival else (t > 0))
        if self._log_relative_delta(self.width * t) < -650:
            small = math.exp(self._scaled_log_tail(t, right=t > 0))
            return small if survival == (t > 0) else 1.0 - small
        if t <= 0:
            lower = self.integral(-math.inf, t) / self.normalizer
            value = 1.0 - lower if survival else lower
        else:
            upper = self.integral(t, math.inf) / self.normalizer
            value = upper if survival else 1.0 - upper
        return min(max(value, 0.0), 1.0)

    def _log_change(self, origin, delta):
        """Log-density change from a tail endpoint, retaining tiny offsets."""
        if not math.isfinite(delta):
            return -math.inf
        if abs(delta) < 1e-3:
            tangent = math.tanh(origin)
            reciprocal_cosh = 2 * math.exp(-abs(origin)) / (1 + math.exp(-2 * abs(origin)))
            first, second = 0.0, 0.0
            for node, weight in [
                (-0.7745966692414834, 5 / 9),
                (0.0, 8 / 9),
                (0.7745966692414834, 5 / 9),
            ]:
                point = 0.5 * delta * (node + 1)
                ch, sh = math.cosh(point), math.sinh(point)
                denominator = ch + tangent * sh
                first += weight * (tangent * ch + sh) / denominator
                second += weight / denominator
            return (
                -self.power * (0.5 * delta) * first
                - self.nu * (0.5 * delta) * reciprocal_cosh * second
            )
        destination = origin + delta
        absolute, initial = abs(destination), abs(origin)
        cosh_change = (
            absolute
            - initial
            + math.log1p(math.exp(-2 * absolute))
            - math.log1p(math.exp(-2 * initial))
        )
        if destination * origin >= 0:
            a, b = math.exp(-absolute), math.exp(-initial)
            difference = initial - absolute
            change = b * math.expm1(difference) if difference <= 0 else -a * math.expm1(-difference)
            orientation = origin if destination == 0 else destination
            angle_change = -2 * math.copysign(1.0, orientation) * math.atan(change / (1 + a * b))
        else:
            angle_change = _angle(destination) - _angle(origin)
        return -self.power * cosh_change - self.nu * angle_change

    def _log_tail(self, t, right):
        """Integrate a tail after factoring out its potentially underflowing density."""
        if self._log_relative_delta(self.width * t) >= -650:
            probability = self.probability(t, survival=right)
            if probability >= np.finfo(float).tiny:
                return math.log(probability)
        return self._scaled_log_tail(t, right)

    def _scaled_log_tail(self, t, right):
        """Scale before subnormal probabilities lose relative precision."""
        origin = self.center + self.width * t
        base = self._log_relative_delta(self.width * t)
        if not math.isfinite(base):
            return -math.inf
        reciprocal_cosh = 2 * math.exp(-abs(origin)) / (1 + math.exp(-2 * abs(origin)))
        derivative = self.power * math.tanh(origin) + self.nu * reciprocal_cosh
        decay = abs(derivative)
        if not math.isfinite(decay) or decay <= 0:
            raise ConvergenceError("Pearson Type IV log-tail cannot resolve its endpoint decay")
        direction = 1 if right else -1

        def kernel(distance):
            change = self._log_change(origin, direction * distance / decay)
            return math.exp(min(change, 0.0))

        points = [0.0, math.inf]
        if self.power < 0.25:
            bounds = (t, math.inf) if right else (-math.inf, t)
            points = sorted({abs(u - t) * self.width * decay for u in self._splits(*bounds)})
        mass = math.fsum(
            _checked_quad(kernel, a, b, epsabs=1e-12, epsrel=1e-11) for a, b in pairwise(points)
        )
        if mass <= 0:
            raise ConvergenceError("Pearson Type IV scaled log-tail has no resolved mass")
        return base - math.log(decay) + math.log(mass) - self.log_coordinate_mass

    def log_probability(self, t, survival=False):
        """Return a log probability, integrating the smaller tail in log scale."""
        if math.isnan(t):
            return math.nan
        if math.isinf(t):
            return 0.0 if ((t < 0) if survival else (t > 0)) else -math.inf
        if t <= 0:
            lower = self._log_tail(t, right=False)
            return _log_complement(lower) if survival else lower
        upper = self._log_tail(t, right=True)
        return upper if survival else _log_complement(upper)

    def _prepare_solution(self):
        """Build a high-accuracy dense CDF used only to propose inverse values."""
        if self._solution is not None:
            return self._solution
        if self._solution_failed:
            return None
        left_mass = self.probability(-12.0)
        try:
            # DOP853 can divide by zero in its step error estimate when
            # both error norms underflow. Abandon only the optional proposal.
            with np.errstate(invalid="raise", divide="raise", over="raise"):
                solution = solve_ivp(
                    lambda t, y: [self.kernel(t) / self.normalizer],
                    (-12.0, 12.0),
                    [left_mass],
                    method="DOP853",
                    dense_output=True,
                    rtol=2e-12,
                    atol=2e-14,
                    max_step=0.5,
                )
        except (ArithmeticError, ValueError, RuntimeError):
            self._solution_failed = True
            return None
        if not solution.success or solution.sol is None or not np.isfinite(solution.y).all():
            self._solution_failed = True
            return None
        self._solution = solution
        return solution

    def inverse(self, probability, survival=False):
        """Invert a monotone integrated CDF, never a distribution approximation."""
        if self.nu == 0 and probability == 0.5:
            return 0.0
        target = probability
        tail = survival
        if target > 0.5:
            target, tail = 1.0 - target, not tail
        approximate = None
        if target >= 1e-9 and self.power >= 0.25:
            # The dense solution is only an accelerator. If its solver
            # fails, use the independent direct quadrature equation below.
            try:
                solution = self._prepare_solution()
                if solution is not None:
                    cdf_target = 1.0 - target if tail else target
                    if solution.y[0, 0] < cdf_target < solution.y[0, -1]:
                        approximate = _quantile_root(
                            lambda t: float(solution.sol(t)[0]) - cdf_target,
                            -12.0,
                            12.0,
                            xtol=2e-13,
                            rtol=5e-14,
                        )
            except (RuntimeError, ValueError, ArithmeticError):
                approximate = None
            if approximate is not None:
                residual = self.probability(approximate, tail) - target
                if abs(residual) <= max(5e-15, 5e-12 * target):
                    return self.center + self.width * approximate
        # Check/refine the proposal against direct quadrature. The fallback is
        # the same proper density, not a Gaussian or a clipped exponential.
        center = 0.0 if approximate is None else approximate
        spread = 8.0 if approximate is None else 0.05
        direction = -1.0 if tail else 1.0

        def objective(t):
            """Return an increasing, direct-tail quantile equation."""
            return direction * (self.probability(t, tail) - target)

        for _ in range(60):
            lower, upper = center - spread, center + spread
            if objective(lower) <= 0 <= objective(upper):
                root = _quantile_root(
                    objective,
                    lower,
                    upper,
                    xtol=min(2e-13, 2e-14 / self.width),
                    rtol=1e-15,
                    maxiter=200,
                )
                return self.center + self.width * root
            spread *= 2
        raise ConvergenceError(
            "Unable to bracket a Pearson Type IV quantile using its integrated density"
        )


@functools.lru_cache(maxsize=64)
def _shape_data(m, nu):
    """Cache affine-invariant numerical work for the same Type IV shape."""
    return _Type4Shape(m, nu)


class Type4Spec(BasePearsonSpec):
    """Pearson Type IV distribution with finite m > 1/2 and positive scale.

    Parameters
    ----------
    m : float
        Tail shape, greater than one half.
    nu : float
        Signed asymmetry shape.
    loc, scale : float
        Finite affine location and positive finite scale.
    alpha, lambda_ : float, optional
        Legacy aliases for scale and location.

    Notes
    -----
    Construction raises ``PrecisionError`` if ``2*m-1`` overflows or if the
    coordinate-mode width is smaller than float64 coordinate resolution.
    Unreliable quadrature raises ``ConvergenceError``. Quantiles outside the
    float64 physical range return an infinity with ``PearsonPrecisionWarning``.
    Log-tail methods preserve probabilities below ordinary PDF/CDF underflow.
    """

    kind: ClassVar[PearsonType] = PearsonType.IV
    scipy_shapes: ClassVar[tuple[str, ...]] = ("m", "nu")
    parameters: ClassVar[tuple[dict[str, Any], ...]] = (
        {"name": "m", "constraint": "m > 0.5", "finite": True, "default": 2.0},
        {"name": "nu", "constraint": None, "finite": True, "default": 0.0},
        {"name": "loc", "constraint": None, "finite": True, "default": 0.0},
        {"name": "scale", "constraint": "positive", "finite": True, "default": 1.0},
    )

    def __init__(self, *, m=2.5, nu=0.0, loc=_UNSET, scale=_UNSET, alpha=None, lambda_=None):
        """Validate affine parameters and initialize the proper normalized shape."""
        if alpha is not None and scale is not _UNSET:
            raise ValueError("Type IV received both 'alpha' and 'scale'")
        if lambda_ is not None and loc is not _UNSET:
            raise ValueError("Type IV received both 'lambda_' and 'loc'")
        if loc is _UNSET:
            loc = 0.0 if lambda_ is None else lambda_
        if scale is _UNSET:
            scale = 1.0 if alpha is None else alpha
        if not np.all(np.isfinite([m, nu, loc, scale])):
            raise ValueError("Pearson Type IV parameters must all be finite")
        if m <= 0.5:
            raise ValueError("Shape parameter 'm' must be > 0.5")
        if scale <= 0:
            raise ValueError("Scale parameter must be positive")
        m, nu, loc, scale = map(float, [m, nu, loc, scale])
        super().__init__(m=m, nu=nu, loc=loc, scale=scale)
        self.m, self.nu, self.lambda_, self.alpha = m, nu, loc, scale
        self._shape = _shape_data(m, nu)

    def _coordinate(self, x):
        """Map a physical scalar without overflowing a representable ratio."""
        distance = x - self.lambda_
        z = distance / self.alpha
        if math.isfinite(z) or not math.isfinite(x):
            return math.asinh(z)
        if not math.isfinite(distance):
            # Opposite large physical values can have a modest standardized
            # difference: divide first, then subtract, before using logs.
            z = x / self.alpha - self.lambda_ / self.alpha
            if math.isfinite(z):
                return math.asinh(z)
        if math.isfinite(distance):
            log_ratio = math.log(abs(distance)) - math.log(self.alpha)
        else:
            log_ratio = float(
                np.logaddexp(math.log(abs(x)), math.log(abs(self.lambda_)))
            ) - math.log(self.alpha)
        return math.copysign(log_ratio + math.log(2.0), distance)

    def _from_coordinate(self, value):
        """Map back while preserving cancellation of an overflowing product."""
        if abs(value) < 350:
            coordinate = math.sinh(value)
            product = self.alpha * coordinate
            result = self.lambda_ + product
            if not math.isfinite(product):
                result = self.alpha * (coordinate + self.lambda_ / self.alpha)
        else:
            log_size = math.log(self.alpha) + abs(value) - math.log(2.0)
            if log_size <= math.log(np.finfo(float).max):
                result = self.lambda_ + math.copysign(math.exp(log_size), value)
            elif log_size <= math.log(np.finfo(float).max) + math.log(2.0):
                half = math.copysign(math.exp(log_size - math.log(2.0)), value)
                result = 2.0 * (half + 0.5 * self.lambda_)
            else:
                result = math.copysign(math.inf, value)
        if not math.isfinite(result):
            warnings.warn(
                "Pearson Type IV quantile exceeds the float64 physical range",
                PearsonPrecisionWarning,
                stacklevel=2,
            )
        return result

    def logpdf(self, x):
        """Return the normalized log density without reconstructing a huge integral."""
        x = float(x)
        if math.isnan(x):
            return math.nan
        if math.isinf(x):
            return -math.inf
        coordinate = self._coordinate(x)
        return (
            self._shape.log_relative(coordinate)
            - self._shape.log_coordinate_mass
            - math.log(self.alpha)
            - _log_cosh(coordinate)
        )

    def pdf(self, x):
        """Return the normalized density from its stable logarithm."""
        log_value = self.logpdf(x)
        if math.isnan(log_value):
            return math.nan
        return math.exp(log_value) if log_value <= math.log(np.finfo(float).max) else math.inf

    def cdf(self, x):
        """Integrate the normalized density to x; return a monotone probability."""
        x = float(x)
        if math.isnan(x):
            return math.nan
        if math.isinf(x):
            return 0.0 if x < 0 else 1.0
        t = (self._coordinate(x) - self._shape.center) / self._shape.width
        return self._shape.probability(t)

    def sf(self, x):
        """Integrate the upper tail directly, preserving small survival values."""
        x = float(x)
        if math.isnan(x):
            return math.nan
        if math.isinf(x):
            return 1.0 if x < 0 else 0.0
        t = (self._coordinate(x) - self._shape.center) / self._shape.width
        return self._shape.probability(t, survival=True)

    def logcdf(self, x):
        """Return a log-CDF that remains finite below probability underflow."""
        x = float(x)
        if math.isnan(x):
            return math.nan
        if math.isinf(x):
            return -math.inf if x < 0 else 0.0
        t = (self._coordinate(x) - self._shape.center) / self._shape.width
        return self._shape.log_probability(t)

    def logsf(self, x):
        """Return a directly integrated logarithmic upper tail."""
        x = float(x)
        if math.isnan(x):
            return math.nan
        if math.isinf(x):
            return 0.0 if x < 0 else -math.inf
        t = (self._coordinate(x) - self._shape.center) / self._shape.width
        return self._shape.log_probability(t, survival=True)

    def ppf(self, q):
        """Invert the proper CDF, including exact endpoints and invalid inputs."""
        q = float(q)
        if not 0 <= q <= 1:
            return math.nan
        if q == 0:
            return -math.inf
        if q == 1:
            return math.inf
        return self._from_coordinate(self._shape.inverse(q))

    def isf(self, q):
        """Invert the directly integrated survival function without 1-q cancellation."""
        q = float(q)
        if not 0 <= q <= 1:
            return math.nan
        if q == 0:
            return math.inf
        if q == 1:
            return -math.inf
        return self._from_coordinate(self._shape.inverse(q, survival=True))

    def entropy(self):
        """Integrate differential entropy in the same normalized coordinate."""

        def integrand(t):
            """Integrate -log(pdf) against normalized coordinate probability."""
            coordinate = self._shape.center + self._shape.width * t
            weight = self._shape.kernel(t) / self._shape.normalizer
            if weight == 0:
                return 0.0
            log_pdf = (
                self._shape.log_relative(coordinate)
                - self._shape.log_coordinate_mass
                - math.log(self.alpha)
                - _log_cosh(coordinate)
            )
            return -weight * log_pdf

        return sum(
            _checked_quad(integrand, a, b, epsabs=1e-10, epsrel=1e-10)
            for a, b in pairwise(self._shape._splits(-math.inf, math.inf))
        )

    def pdf_vec(self, x):
        """Evaluate the scalar PDF over arbitrary NumPy shapes."""
        values = np.asarray(x, dtype=float)
        return np.array([self.pdf(value) for value in values.ravel()]).reshape(values.shape)

    def logpdf_vec(self, x):
        """Evaluate the scalar log-PDF over arbitrary NumPy shapes."""
        values = np.asarray(x, dtype=float)
        return np.array([self.logpdf(value) for value in values.ravel()]).reshape(values.shape)

    def cdf_vec(self, x):
        """Evaluate the integrated CDF over arbitrary NumPy shapes."""
        values = np.asarray(x, dtype=float)
        return np.array([self.cdf(value) for value in values.ravel()]).reshape(values.shape)

    def ppf_vec(self, q):
        """Evaluate the checked inverse CDF over arbitrary NumPy shapes."""
        values = np.asarray(q, dtype=float)
        return np.array([self.ppf(value) for value in values.ravel()]).reshape(values.shape)

    def mean(self) -> float:
        """
        Mean of the distribution.

        For Pearson Type IV, the mean is:
            μ = λ - αν/r
        where r = 2(m-1).

        Exists when m > 1 (r > 0).
        """
        r = 2 * (self.m - 1)  # r = 2m - 2
        if r <= 0:  # m <= 1
            return np.nan
        return self.lambda_ - _product_ratio(self.alpha, self.nu, r)

    def var(self) -> float:
        """
        Variance of the distribution.

        For Pearson Type IV, the variance is:
            σ² = α²(r² + ν²) / (r²(r-1))
        where r = 2(m-1).

        This simplifies to σ² = α²/(r-1) when ν=0 (Type VII).
        Exists when m > 3/2 (r > 1).
        """
        r = 2 * (self.m - 1)
        if r <= 1:  # m <= 3/2
            return np.inf
        standard_deviation = _product_ratio(
            self.alpha, math.hypot(1.0, self.nu / r), math.sqrt(r - 1)
        )
        return standard_deviation * standard_deviation

    def skew(self) -> float:
        """
        Skewness of the distribution (γ₁).

        For Pearson Type IV, the skewness is:
            γ₁ = -4νr√(r-1) / (r(r-2)√A)
               = -4ν√(r-1) / ((r-2)√A)
        where r = 2(m-1) and A = r² + ν².

        The sign is negative when ν > 0 (left-skewed).
        Exists when m > 2 (r > 2).
        """
        r = 2 * (self.m - 1)
        if r <= 2:  # m <= 2
            return np.nan
        maximum = max(r, abs(self.nu))
        nu_fraction = (self.nu / maximum) / math.hypot(r / maximum, self.nu / maximum)
        return -4 * nu_fraction * (math.sqrt(r - 1) / (r - 2))

    def kurt(self) -> float:
        """
        Kurtosis of the distribution (Pearson's β₂).

        For Pearson Type IV, the kurtosis is:
            β₂ = [3(r-1)/(r-3)] * [1 + 8ν²/((r-2)(r²+ν²))]
        where r = 2(m-1).

        Exists when m > 5/2 (r > 3).
        """
        r = 2 * (self.m - 1)
        if r <= 3:  # m <= 5/2
            return np.nan

        # Exact formula
        maximum = max(r, abs(self.nu))
        nu_fraction = (self.nu / maximum) / math.hypot(r / maximum, self.nu / maximum)
        term1 = 3 * ((r - 1) / (r - 3))
        term2 = 1 + 8 * nu_fraction**2 / (r - 2)
        return term1 * term2

    def moment(self, order):
        """Physical raw moment, finite for order < 2*m-1."""
        from ..core._raw_moments import raw_moment

        return raw_moment(self.kind.name, (self.m, self.nu), self.lambda_, self.alpha, order)

    def _get_support(self) -> tuple[float, float]:
        """Get the support of the distribution."""
        return (-np.inf, np.inf)

    def rvs(
        self,
        size: int | tuple[int, ...] | None = None,
        random_state: np.random.Generator | np.random.RandomState | int | None = None,
    ) -> float | np.ndarray:
        """
        Generate random variates from the distribution.

        Uses inverse transform sampling: X = PPF(U) where U ~ Uniform(0,1),
        with SciPy ``rvs`` semantics.

        Parameters
        ----------
        size : int or tuple of ints, optional
            Output shape. ``None`` (default) returns a scalar float;
            ``size=1`` returns a shape-(1,) array.
        random_state : None, int, Generator, or RandomState, optional
            Source of randomness. ``None`` draws from a fresh default
            Generator; an int seeds a new Generator.

        Returns
        -------
        float or np.ndarray
            A scalar when ``size`` is None, otherwise an array of shape
            ``size``.
        """
        if isinstance(random_state, np.random.RandomState):
            u = random_state.uniform(0.0, 1.0, size=size)
        else:
            rng = (
                random_state
                if isinstance(random_state, np.random.Generator)
                else np.random.default_rng(random_state)
            )
            u = rng.uniform(0.0, 1.0, size=size)

        if np.ndim(u) == 0:
            return float(self.ppf(float(u)))
        samples = np.array([self.ppf(float(ui)) for ui in np.ravel(u)])
        return samples.reshape(np.shape(u))

    @classmethod
    def from_moments(cls, mean: float, var: float, skew: float, kurt: float) -> "Type4Spec":
        """
        Create Type IV spec from moments using exact algebraic formulas.

        Parameters
        ----------
        mean : float
            Target mean
        var : float
            Target variance (must be positive)
        skew : float
            Target skewness (γ₁)
        kurt : float
            Target kurtosis (Pearson's β₂, must be > 3 for Type IV)

        Returns
        -------
        Type4Spec
            Distribution specification matching the given moments
        """
        # Use absolute skewness to get parameters for the "positive skew" version
        # then reflect if necessary.
        # This avoids issues with sign conventions in the helper.

        # Get Pearson differential equation coefficients for positive skew.
        # Solve in mean-centered coordinates and shift afterwards: the
        # uncentered coefficients contain mean**2 terms whose cancellation
        # destroys the discriminant when |mean| is large relative to the
        # standard deviation.
        params = pearson_coefficients_from_variance(0.0, var, abs(skew), kurt)

        b0 = params["b0"]
        b1 = params["b1"]
        b2 = params["b2"]
        a0 = params["a0"]

        # Calculate Type IV parameters
        # m = 1 / (2 * b2)
        if b2 <= 0:
            raise ValueError(
                "Moments result in invalid shape parameter m (b2 <= 0). Not a Type IV distribution?"
            )

        m = 1.0 / (2.0 * b2)

        # lambda = -b1 / (2 * b2)
        lambda_ = -b1 / (2.0 * b2)

        # alpha calculation
        disc = 4.0 * b0 * b2 - b1**2
        if disc <= 0:
            raise ValueError(
                f"Moments do not correspond to Pearson Type IV (discriminant {disc} <= 0)"
            )

        alpha = np.sqrt(disc) / (2.0 * b2)

        # nu calculation
        # nu = -(b1 + 2*b2*a0) / (2*b2^2*alpha)
        nu = -(b1 + 2.0 * b2 * a0) / (2.0 * b2**2 * alpha)

        # lambda_ is the centered location. Reflect it about zero for
        # negative skewness, then restore the requested mean.
        if skew < 0:
            nu = -nu
            lambda_ = -lambda_
        lambda_ = mean + lambda_

        return cls(m=m, nu=nu, scale=alpha, loc=lambda_)
