"""Family-specific likelihood and unbiased sample L-moment fitting."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq, least_squares
from scipy.special import betaln, digamma, polygamma

from ..exceptions import ConvergenceError, MomentDomainError, PrecisionError, UnsupportedTypeError
from ._factory import FrozenPearson, PearsonType
from ._fit import validate_sample

FamilyMethod = Literal["MLE", "LMOM"]
_Sample = NDArray[np.float64]
_Bounds = tuple[float, float]
_P = PearsonType
_BOUNDED = {_P.I, _P.II, _P.VIII, _P.IX, _P.XII}
_SUPPORTED = _BOUNDED | {_P.NORMAL, _P.III, _P.V, _P.X}
# Numerical solve limits. A solution against a guard is never returned as an estimate.
_LOG_MIN, _LOG_MAX = math.log(1e-8), math.log(1e7)


@dataclass(frozen=True)
class FamilyFitDiagnostics:
    """Diagnostics for a specified family. Only successful estimates return a record."""

    method: FamilyMethod
    kind: PearsonType
    n: int
    parameter_items: tuple[tuple[str, float], ...]
    support: _Bounds
    bounds: _Bounds | None
    n_below: int
    n_above: int
    solver: str
    function_evaluations: int
    equation_error: float | None
    boundary: bool
    log_likelihood: float | None
    sample_l_moments: _Bounds | None
    fitted_l_moments: _Bounds | None
    matched_orders: tuple[int, ...]

    @property
    def parameters(self) -> dict[str, float]:
        """Fresh keyword parameters for get_dist(kind, **parameters)."""
        return dict(self.parameter_items)

    @property
    def n_outside(self) -> int:
        return self.n_below + self.n_above

    @property
    def converged(self) -> bool:
        """A failed solve raises ConvergenceError instead of returning a partial fit."""
        return True


@dataclass(frozen=True)
class _Solve:
    name: str = "closed_form"
    calls: int = 0
    error: float | None = None
    boundary: bool = False


def _mean(x: _Sample) -> float:
    # Shift one-sided data first so the spread survives a large common offset.
    origin = min(max(0.0, float(x.min())), float(x.max()))
    delta = x - origin
    try:
        return origin + math.fsum(delta) / x.size
    except OverflowError:
        return origin + math.fsum(delta / x.size)


def _l_scale(x: _Sample) -> float:
    """Half the unbiased mean absolute pairwise difference, using rank spacings."""
    n = x.size
    i = np.arange(1, n, dtype=float)
    return math.fsum(np.diff(np.sort(x)) * (i / n) * ((n - i) / (n - 1)))


def _symmetric_l_scale(x: _Sample, bounds: _Bounds, kind: PearsonType) -> float:
    """Resolve the uniform boundary before rounding the normalized observations."""
    lo, hi = bounds
    target = _l_scale(x) / (hi - lo)
    if abs(target - 1 / 6) > 32 * math.ulp(1 / 6):
        return target
    # The spacing sum is nonnegative. Near equality, decide the sign
    # exactly from the equivalent rank sum of the binary inputs.
    n = int(x.size)
    rank_sum = sum((2 * i + 1 - n) * Fraction(float(v)) for i, v in enumerate(np.sort(x)))
    gap = 6 * rank_sum - n * (n - 1) * (Fraction(hi) - Fraction(lo))
    if gap == 0 and kind == _P.VIII:
        return 1 / 6
    if (kind == _P.II and gap >= 0) or (kind == _P.VIII and gap < 0):
        raise MomentDomainError("L-scale outside the requested symmetric beta family")
    raise PrecisionError("Cannot resolve the symmetric beta shape next to the uniform boundary")


def _root(equation: Callable[[float], float]) -> tuple[float, _Solve]:
    """Bracket a positive parameter in log space and check the solved equation."""

    def residual(log_shape: float) -> float:
        return float(equation(math.exp(log_shape)))

    left, right = residual(_LOG_MIN), residual(_LOG_MAX)
    if not (math.isfinite(left) and math.isfinite(right) and left * right < 0):
        raise PrecisionError("Shape root is unresolved inside the numerical search range")
    try:
        x, info = brentq(residual, _LOG_MIN, _LOG_MAX, xtol=2e-14, full_output=True, disp=False)
    except (RuntimeError, ValueError) as exc:
        raise ConvergenceError("Could not solve the shape equation") from exc
    error = abs(residual(x))
    if not info.converged or not math.isfinite(error) or error > 1e-9:
        raise ConvergenceError(f"Shape equation failed the residual check ({error})")
    return math.exp(x), _Solve("brentq", int(info.function_calls), error)


def _beta_l_scale(a: float, b: float) -> float:
    """L2 of a unit beta via the gamma duplication identity."""
    t = a + b
    return math.exp(betaln(0.5, t) - betaln(0.5, a) - betaln(0.5, b) - math.log(t))


def _beta_mle(y: _Sample, targets: _Sample) -> tuple[float, float, _Solve]:
    """Zeros of the two mean log-likelihood scores at fixed endpoints."""
    p = _mean(y)
    variance = _mean((y - p) ** 2)
    if variance <= 0:
        raise PrecisionError("Cannot resolve beta dispersion")
    total = p * (1 - p) / variance - 1
    start = np.clip(np.array([p, 1 - p]) * total, 1e-6, 1e6)

    def score(log_shapes):
        shapes = np.exp(log_shapes)
        return digamma(shapes) - digamma(shapes.sum()) - targets

    def jac(log_shapes):
        shapes = np.exp(log_shapes)
        return (np.diag(polygamma(1, shapes)) - polygamma(1, shapes.sum())) * shapes

    try:
        result = least_squares(
            score,
            np.log(start),
            jac=jac,
            bounds=(_LOG_MIN, _LOG_MAX),
            ftol=1e-14,
            xtol=1e-14,
            gtol=1e-14,
            max_nfev=200,
        )
        if not result.success:
            raise ConvergenceError(f"Beta score solve failed: {result.message}")
        if np.any(result.active_mask):
            raise PrecisionError("Beta shape reached a numerical search limit")
        residual = score(result.x)
        # A tiny score alone can hide a poor root for very concentrated laws.
        correction = np.linalg.solve(jac(result.x), residual)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        if isinstance(exc, (PrecisionError, ConvergenceError)):
            raise
        raise ConvergenceError("Could not solve the beta scores") from exc
    error = float(np.max(np.abs(residual)))
    if not (error <= 1e-9 and np.max(np.abs(correction)) <= 1e-7):
        raise ConvergenceError("Beta score or log-shape correction unresolved")
    a, b = np.exp(result.x)
    return float(a), float(b), _Solve("least_squares", int(result.nfev), error)


def _beta_shapes(
    y: _Sample,
    right: _Sample,
    kind: PearsonType,
    method: FamilyMethod,
    symmetric_target: float | None = None,
) -> tuple[float, float, _Solve]:
    p = _mean(y)
    if method == "MLE":
        # Log distances must retain tiny gaps at both physical endpoints.
        nearest = np.minimum(y, right)
        near, far = np.log(nearest), np.log1p(-nearest)
        left_log = _mean(np.where(y <= right, near, far))
        right_log = _mean(np.where(y <= right, far, near))
    if kind == _P.IX:
        m = -1 / right_log if method == "MLE" else (1 - p) / p
        if not 0 < m < 1:
            raise MomentDomainError("No admissible Type IX estimate with 0 < m < 1")
        return 1.0, m, _Solve()
    if kind in (_P.II, _P.VIII):
        if method == "MLE":
            target = (left_log + right_log) / 2
            if kind == _P.VIII and target >= -1:
                # The concave likelihood increases up to the included uniform boundary.
                return 1.0, 1.0, _Solve(boundary=True)
            if kind == _P.II and target <= -1:
                raise MomentDomainError("No Type II maximum above the open uniform boundary")
            shape, solve = _root(lambda m: digamma(m) - digamma(2 * m) - target)
        else:
            assert symmetric_target is not None
            target = symmetric_target
            if not 0 < target < 0.25:
                raise MomentDomainError("L-scale outside the symmetric beta range")
            if target == 1 / 6 and kind == _P.VIII:
                return 1.0, 1.0, _Solve(boundary=True)
            if (kind == _P.II and target >= 1 / 6) or (kind == _P.VIII and target < 1 / 6):
                raise MomentDomainError("L-scale outside the requested symmetric beta family")
            shape, solve = _root(lambda m: math.log(_beta_l_scale(m, m) / target))
        if (kind == _P.II and shape <= 1) or (kind == _P.VIII and shape > 1):
            raise PrecisionError("Cannot resolve the symmetric beta shape at the uniform boundary")
        return shape, shape, solve
    if method == "MLE":
        return _beta_mle(y, np.array([left_log, right_log]))
    scale = _l_scale(y)
    if not 0 < scale < p * (1 - p):
        raise MomentDomainError("L-scale outside the beta range for the sample mean")
    total, solve = _root(lambda t: math.log(_beta_l_scale(t * p, t * (1 - p)) / scale))
    return total * p, total * (1 - p), solve


def _bounded(x: _Sample, kind: PearsonType, method: FamilyMethod, bounds: _Bounds):
    lo, hi = bounds
    width = hi - lo
    if not math.isfinite(width):
        raise PrecisionError("Cannot represent the support width")
    if np.any(x <= lo) or np.any(x >= hi):
        raise MomentDomainError("Bounded fits require observations strictly inside fixed bounds")
    y = (x - lo) / width
    right = (hi - x) / width
    if np.any(y <= 0) or np.any(right <= 0) or np.min(y) == np.max(y):
        raise PrecisionError("Normalized observations lost endpoint or sample resolution")
    symmetric_target = (
        _symmetric_l_scale(x, bounds, kind)
        if method == "LMOM" and kind in (_P.II, _P.VIII)
        else None
    )
    a, b, solve = _beta_shapes(y, right, kind, method, symmetric_target)
    if kind == _P.I:
        params = dict(a=a, b=b, loc=lo, scale=width)
    elif kind == _P.XII:
        params = dict(m=a, n=b, lambda_=lo + width / 2, sigma=width / 2)
    elif kind == _P.IX:
        params = dict(m=b, loc=hi, a=width)
    else:
        params = dict(m=a - 1 if kind == _P.II else a, loc=lo + width / 2, a=width / 2)
    orders = (1,) if kind == _P.IX else (2,) if kind in (_P.II, _P.VIII) else (1, 2)
    fitted = (width * (a / (a + b)), width * _beta_l_scale(a, b)) if method == "LMOM" else None
    return params, solve, fitted, orders


def _gamma(z: _Sample, inverse: bool, method: FamilyMethod) -> tuple[float, float, _Solve]:
    """Estimate the two parameters of a gamma or inverse gamma with known origin."""
    if method == "LMOM":
        mean = _mean(z)
        ratio = _l_scale(z) / mean
        if not 0 < ratio < 1:
            raise MomentDomainError("The gamma L-scale ratio must be strictly between zero and one")
        k, solve = _root(lambda u: -math.log(u) - betaln(0.5, u) - math.log(ratio))
        return (k + 1, mean * k, solve) if inverse else (k, mean / k, solve)
    # The reciprocal of an inverse gamma is gamma. Work with relative values
    # so a large or small measurement unit does not alter the shape score.
    unit = float(np.min(z) if inverse else np.max(z))
    values = unit / z if inverse else z / unit
    if np.any(values == 0):
        raise PrecisionError("Gamma fit lost sample resolution")
    mean = _mean(values)
    gap = math.log(mean) - _mean(np.log(values))
    k, solve = _root(lambda u: math.log(u) - digamma(u) - gap)
    scale = unit * (k / mean if inverse else mean / k)
    return k, scale, solve


def _estimate(x: _Sample, method: FamilyMethod, kind: PearsonType, bounds: _Bounds | None):
    """Return the fitted L-location relative to the lower bound (zero for normal)."""
    if kind == _P.NORMAL:
        mu = _mean(x)
        if method == "MLE":
            centered = x - mu
            unit = float(np.max(np.abs(centered)))
            standardized = centered / unit
            if abs(math.fsum(standardized) / x.size) > 1e-8:
                raise PrecisionError("Normal MLE location is unresolved relative to sample spread")
            scale = unit * math.sqrt(_mean(np.square(standardized)))
        else:
            scale = math.sqrt(math.pi) * _l_scale(x)
        return dict(loc=mu, scale=scale), _Solve(), (mu, scale / math.sqrt(math.pi)), (1, 2)
    if bounds is None:
        # Two-parameter exponential. Only its likelihood pins loc to the minimum.
        if method == "MLE":
            loc = float(np.min(x))
            theta = _mean(x - loc)
        else:
            theta = 2 * _l_scale(x)
            origin = float(x.min())
            loc = math.fsum((origin, _mean(x - origin), -theta))
        return (
            dict(loc=loc, theta=theta),
            _Solve(boundary=method == "MLE"),
            (theta, theta / 2),
            (1, 2),
        )
    if kind in _BOUNDED:
        return _bounded(x, kind, method, bounds)
    loc = bounds[0]
    z = x - loc
    if kind == _P.X:
        if np.any(z < 0):
            raise MomentDomainError("Exponential observations must be at or above the fixed origin")
        theta = _mean(z)
        return dict(loc=loc, theta=theta), _Solve(), (theta, theta / 2), (1,)
    if np.any(z <= 0):
        raise MomentDomainError("Gamma observations must be strictly above the fixed origin")
    inverse = kind == _P.V
    k, scale, solve = _gamma(z, inverse, method)
    params = dict(loc=loc, m=k, beta=scale) if inverse else dict(loc=loc, k=k, theta=scale)
    fitted = None
    if method == "LMOM":
        u = k - 1 if inverse else k
        mean = scale / u if inverse else scale * k
        fitted = (mean, mean * math.exp(-math.log(u) - betaln(0.5, u)))
    return params, solve, fitted, (1, 2)


def estimate_family(
    data: ArrayLike,
    method: FamilyMethod,
    kind: PearsonType | None,
    bounds: _Bounds | None,
    make: Callable[..., FrozenPearson],
) -> tuple[FrozenPearson, FamilyFitDiagnostics]:
    """Return a checked family fit without calculating or classifying four moments."""
    if method not in ("MLE", "LMOM"):
        raise ValueError(f"Unknown fitting method: {method}")
    if not isinstance(kind, PearsonType) or kind not in _SUPPORTED:
        raise UnsupportedTypeError(f"{method} requires an explicitly supported PearsonType family")
    if kind in _BOUNDED:
        if bounds is None or not all(map(math.isfinite, bounds)) or bounds[0] >= bounds[1]:
            raise ValueError("A bounded family requires fixed finite bounds")
    elif kind == _P.NORMAL:
        if bounds is not None:
            raise ValueError("Normal fitting does not accept bounds")
    elif kind != _P.X or bounds is not None:
        if bounds is None or not math.isfinite(bounds[0]) or bounds[1] != math.inf:
            raise ValueError("Use bounds=(known_origin, np.inf) for this family")
    x = validate_sample(data)
    if np.min(x) == np.max(x):
        raise MomentDomainError("Family fitting requires at least two distinct observations")
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            params, solve, fitted, orders = _estimate(x, method, kind, bounds)
            if not all(math.isfinite(v) for v in params.values()):
                raise PrecisionError("Fitted parameters exceed float64 range")
            params = {key: float(value) for key, value in params.items()}
            law = make(kind, **params)
            lower, upper = map(float, law.support())
            if bounds is not None and (lower, upper) != bounds:
                raise PrecisionError("The fitted law cannot reproduce the fixed endpoints exactly")
            below, above = int(np.sum(x < lower)), int(np.sum(x > upper))
            likelihood = None
            targets = None
            if method == "MLE":
                if below or above:
                    raise MomentDomainError("A likelihood fit cannot exclude observations")
                logs = np.asarray(law.logpdf(x))
                if not np.isfinite(logs).all():
                    raise PrecisionError("Nonfinite log density at fitted parameters")
                likelihood = math.fsum(logs)
            else:
                targets = (_mean(x), _l_scale(x))
                if (
                    fitted is None
                    or not all(map(math.isfinite, (*fitted, *targets)))
                    or targets[1] <= 0
                ):
                    raise PrecisionError("Unable to resolve the L-moments")
                # Recenter both means at the same observation before comparing.
                # Adding the origin first can erase an entire L-scale residual.
                origin = 0.0 if kind == _P.NORMAL else lower
                anchor = float(x.min())
                for j in orders:
                    residual = (
                        math.fsum((origin, -anchor, fitted[0], -_mean(x - anchor)))
                        if j == 1
                        else fitted[1] - targets[1]
                    )
                    if not math.isfinite(residual) or abs(residual) > 1e-8 * targets[1]:
                        raise PrecisionError("Fitted L-moment residual exceeds numerical tolerance")
                fitted = (origin + fitted[0], fitted[1])
                if not math.isfinite(fitted[0]):
                    raise PrecisionError("Fitted L-location exceeds float64 range")
    except ArithmeticError as exc:
        raise PrecisionError("Cannot resolve this fit in float64") from exc
    return law, FamilyFitDiagnostics(
        method=method,
        kind=kind,
        n=int(x.size),
        parameter_items=tuple(params.items()),
        support=(lower, upper),
        bounds=bounds,
        n_below=below,
        n_above=above,
        solver=solve.name,
        function_evaluations=solve.calls,
        equation_error=solve.error,
        boundary=solve.boundary,
        log_likelihood=likelihood,
        sample_l_moments=targets,
        fitted_l_moments=fitted if method == "LMOM" else None,
        matched_orders=orders if method == "LMOM" else (),
    )
