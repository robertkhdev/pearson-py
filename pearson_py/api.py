"""
Public API functions for pearson_py package.
"""

from collections.abc import Callable
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import ArrayLike

from .core._classify import classify_type
from .core._estimators import FamilyFitDiagnostics, FamilyMethod, estimate_family
from .core._factory import FrozenPearson, PearsonType, build_distribution, build_from_spec
from .core._fit import (
    Convention,
    FitDiagnostics,
    FitResult,
    Method,
    diagnose_fit,
    fit_method_of_moments,
    validate_sample,
)
from .core._moments import check_moment_bounds
from .core._reflection import ReflectedDistribution
from .exceptions import MomentDomainError, PrecisionError, UnsupportedTypeError
from .types._base import BasePearsonSpec
from .types.type0_normal import Type0NormalSpec
from .types.type1_beta import Type1BetaSpec
from .types.type2_symmetric_beta import Type2SymmetricBetaSpec
from .types.type3_gamma import Type3GammaSpec
from .types.type4_general import Type4Spec
from .types.type5_invgamma import Type5Spec
from .types.type6_betaprime import Type6Spec
from .types.type7_student_t import Type7StudentTSpec
from .types.type8_ushaped import Type8Spec
from .types.type9_onesided import Type9Spec
from .types.type10_exponential import Type10Spec
from .types.type11_pareto import Type11Spec
from .types.type12_betalogistic import Type12Spec

__all__ = ["classify_type", "fit", "fit_with_diagnostics", "from_moments", "get_dist"]


_SPEC_REGISTRY: dict[PearsonType, type[BasePearsonSpec]] = {
    PearsonType.NORMAL: Type0NormalSpec,
    PearsonType.I: Type1BetaSpec,
    PearsonType.II: Type2SymmetricBetaSpec,
    PearsonType.III: Type3GammaSpec,
    PearsonType.IV: Type4Spec,
    PearsonType.V: Type5Spec,
    PearsonType.VI: Type6Spec,
    PearsonType.VII: Type7StudentTSpec,
    PearsonType.VIII: Type8Spec,
    PearsonType.IX: Type9Spec,
    PearsonType.X: Type10Spec,
    PearsonType.XI: Type11Spec,
    PearsonType.XII: Type12Spec,
}


_Bounds = tuple[float, float] | None


def _build_normal_from_moments(mean: float, var: float, skew: float, kurt: float) -> FrozenPearson:
    return build_distribution(Type0NormalSpec, loc=mean, scale=np.sqrt(var))


def _build_type2_from_moments(mean: float, var: float, skew: float, kurt: float) -> FrozenPearson:
    spec = Type2SymmetricBetaSpec.from_moments(mean, var, skew, kurt)
    return build_distribution(Type2SymmetricBetaSpec, m=spec.m, a=spec.a, loc=mean)


def _build_type8_from_moments(mean: float, var: float, skew: float, kurt: float) -> FrozenPearson:
    spec = Type8Spec.from_moments(mean, var, skew, kurt)
    return build_distribution(Type8Spec, m=spec.m, a=spec.a, loc=mean)


def _build_type10_from_moments(mean: float, var: float, skew: float, kurt: float) -> FrozenPearson:
    # For exponential: theta = sqrt(var), loc = mean - theta
    theta = np.sqrt(var)
    return build_distribution(Type10Spec, theta=theta, loc=mean - theta)


def _build_generic_from_moments(spec_cls: Any) -> Callable[..., FrozenPearson]:
    def build(mean: float, var: float, skew: float, kurt: float) -> FrozenPearson:
        spec = spec_cls.from_moments(mean, var, skew, kurt)
        return build_from_spec(
            spec, moment_targets=(float(mean), float(var), float(skew), float(kurt))
        )

    return build


_FROM_MOMENTS_BUILDERS: dict[PearsonType, Callable[..., FrozenPearson]] = {
    ptype: _build_generic_from_moments(spec_cls) for ptype, spec_cls in _SPEC_REGISTRY.items()
}
_FROM_MOMENTS_BUILDERS[PearsonType.NORMAL] = _build_normal_from_moments
_FROM_MOMENTS_BUILDERS[PearsonType.II] = _build_type2_from_moments
_FROM_MOMENTS_BUILDERS[PearsonType.VIII] = _build_type8_from_moments
_FROM_MOMENTS_BUILDERS[PearsonType.X] = _build_type10_from_moments


def _validate_bounds(bounds: Any) -> tuple[float, float]:
    try:
        lower, upper = (float(value) for value in bounds)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"bounds must be a (lower, upper) pair of real numbers, got {bounds!r}"
        ) from exc
    if not lower < upper:  # also rejects NaN
        raise ValueError(f"bounds must satisfy lower < upper, got {bounds!r}")
    return lower, upper


def from_moments(
    mean: float,
    var: float,
    skew: float,
    kurt: float,
    /,
    bounds: _Bounds = None,
    *,
    adopt_bounds: bool = False,
) -> FrozenPearson:
    """
    Create a Pearson distribution from moments.

    Parameters
    ----------
    mean : float
        Mean of the distribution
    var : float
        Variance of the distribution
    skew : float
        Skewness of the distribution
    kurt : float
        Kurtosis of the distribution (Pearson's kurtosis, not excess)
    bounds : tuple of floats, optional
        Known ``(lower, upper)`` support, either end possibly infinite. Four
        moments determine the support. Verification checks each endpoint
        to within ``1e-4`` standard deviations and leaves the law unchanged.
    adopt_bounds : bool, optional
        For Type I, set this to True to replace the implied endpoints with
        the verified pair. The mean and variance can then differ from the inputs.

    Returns
    -------
    FrozenPearson
        A distribution exposing the frozen scipy.stats interface

    Raises
    ------
    MomentDomainError
        If any moment is non-finite, ``var <= 0``, the moments fall outside
        the valid Pearson domain or cannot be realized by the classified
        type, or ``bounds`` disagrees with the implied support.
        ``MomentDomainError`` is also a ``ValueError``.
    PrecisionError
        If float64 cannot resolve the law, including a Type VII degree of
        freedom that would lose the requested finite fourth moment.
    ValueError
        If the bounds are malformed or adoption is requested without Type I bounds.

    Notes
    -----
    ``classify_type`` maps the moment plane onto Types NORMAL, I, II, III,
    IV, V, VI, VII, VIII, and X; the boundary Types IX, XI, and XII are
    absorbed by neighboring regions and are only constructible explicitly
    via ``get_dist``.
    """
    if bounds is not None:
        bounds = _validate_bounds(bounds)
    if not isinstance(adopt_bounds, bool):
        raise ValueError("adopt_bounds must be a boolean")
    ptype = classify_type(mean, var, skew, kurt)
    if adopt_bounds and (bounds is None or ptype != PearsonType.I):
        raise ValueError("adopt_bounds=True requires explicit bounds and a Type I law")

    builder = _FROM_MOMENTS_BUILDERS.get(ptype)
    if builder is None:
        raise UnsupportedTypeError(f"Type {ptype} not yet implemented")
    reflect = skew < 0 and ptype in {
        PearsonType.III,
        PearsonType.V,
        PearsonType.VI,
        PearsonType.X,
    }
    dist: FrozenPearson
    try:
        if ptype == PearsonType.I and bounds is not None:
            return build_distribution(
                Type1BetaSpec.from_moments(
                    mean, var, skew, kurt, bounds=bounds, adopt_bounds=adopt_bounds
                )
            )
        if reflect:
            # Build the law of -X directly. Reflecting about the requested
            # mean would round tiny endpoint distances away twice.
            dist = ReflectedDistribution(builder(-float(mean), var, -skew, kurt), 0.0)
        else:
            dist = builder(mean, var, skew, kurt)
    except (MomentDomainError, PrecisionError):
        raise
    except ValueError as exc:
        # Type-level parameter recovery reports infeasible moments as plain
        # ValueError; present one exception type for moment-domain failures.
        raise MomentDomainError(str(exc)) from exc
    if bounds is not None:
        lower, upper = dist.support()
        check_moment_bounds(bounds, (float(lower), float(upper)), var, ptype.name)
    return dist


def fit(
    data: ArrayLike,
    /,
    method: Method = "MM",
    *,
    family: PearsonType | None = None,
    bounds: _Bounds = None,
    convention: Convention = "sample",
    adopt_bounds: bool = False,
) -> FrozenPearson:
    """Fit a continuous Pearson law to a finite one-dimensional sample.

    Parameters
    ----------
    data : array_like
        MM requires three distinct observations. Family fits require at least two.
    method : {"MM", "MLE", "LMOM"}, optional
        MM matches four moments and selects the family. MLE maximizes the likelihood
        and LMOM matches unbiased sample L-moments for a specified family.
    family : PearsonType, optional
        Omit for MM. Required for MLE and LMOM. Supported families are NORMAL,
        I, II, III, V, VIII, IX, X and XII.
    bounds : tuple of floats, optional
        MM verifies moment-implied support. MLE and LMOM fix the endpoints for
        bounded families or the origin via (origin, inf) for III, V and optionally X.
        For X without bounds, estimate the origin. NORMAL takes no bounds.
    convention : {"sample", "empirical"}, optional
        MM uses divisor n-1 (default) or n for variance. Both compute skewness and
        Pearson kurtosis from central moments with divisor n.
    adopt_bounds : bool, optional
        For Type I MM only, use the supplied endpoints after successful verification.
        This can change the fitted mean and variance.

    Returns
    -------
    FrozenPearson
        Use fit_with_diagnostics for the targets, support counts and residuals.

    Raises
    ------
    ValueError
        For malformed data, an unknown method or invalid options.
    MomentDomainError
        For a degenerate sample, inadmissible estimates or a support conflict.
    PrecisionError
        When a parameter, moment, endpoint or density cannot be resolved in float64.
    UnsupportedTypeError
        For MLE or LMOM with a missing or unsupported family.
    ConvergenceError
        For an unsuccessful solver or an unresolved estimating equation.
    """
    return fit_with_diagnostics(
        data, method, family=family, bounds=bounds, convention=convention, adopt_bounds=adopt_bounds
    ).distribution


@overload
def fit_with_diagnostics(
    data: ArrayLike,
    /,
    method: Literal["MM"] = "MM",
    *,
    family: PearsonType | None = None,
    bounds: _Bounds = None,
    convention: Convention = "sample",
    adopt_bounds: bool = False,
) -> FitResult[FitDiagnostics]: ...


@overload
def fit_with_diagnostics(
    data: ArrayLike,
    /,
    method: FamilyMethod,
    *,
    family: PearsonType | None = None,
    bounds: _Bounds = None,
    convention: Convention = "sample",
    adopt_bounds: bool = False,
) -> FitResult[FamilyFitDiagnostics]: ...


def fit_with_diagnostics(
    data: ArrayLike,
    /,
    method: Method = "MM",
    *,
    family: PearsonType | None = None,
    bounds: _Bounds = None,
    convention: Convention = "sample",
    adopt_bounds: bool = False,
) -> FitResult[FitDiagnostics | FamilyFitDiagnostics]:
    """Fit once and return a distribution and a record of its moment and support checks.

    Accepts the same options and raises the same fitting errors as ``fit``.
    The returned ``FitResult`` unpacks as ``(distribution, diagnostics)``.
    MM returns FitDiagnostics with Pearson moment residuals. MLE and LMOM return
    FamilyFitDiagnostics with fitted parameters, solver and support checks,
    and either log likelihood or sample and fitted L-moments.
    """
    if method == "MLE" or method == "LMOM":
        if family is None:
            raise UnsupportedTypeError(f"{method} requires an explicit PearsonType family")
        if convention != "sample" or adopt_bounds is not False:
            raise ValueError("convention and adopt_bounds are MM options only")
        if isinstance(bounds, (str, bytes)):
            raise ValueError("bounds must be a pair of endpoints")
        fixed = None if bounds is None else _validate_bounds(bounds)
        fitted, diagnostics = estimate_family(data, method, family, fixed, get_dist)
        return FitResult(fitted, diagnostics)
    if method != "MM":
        raise ValueError(f"Unknown fitting method: {method}")
    if family is not None:
        raise ValueError("MM selects the family from moments. Omit family.")
    if convention not in ("sample", "empirical"):
        raise ValueError("convention must be 'sample' or 'empirical'")
    sample = validate_sample(data)
    targets = fit_method_of_moments(sample, convention)
    if bounds is not None:
        bounds = _validate_bounds(bounds)
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            law = from_moments(*targets, bounds=bounds, adopt_bounds=adopt_bounds)
            return diagnose_fit(law, sample, targets, convention, bounds, adopt_bounds)
    except ArithmeticError as exc:
        raise PrecisionError("Cannot reconstruct the fitted law in float64") from exc


def get_dist(ptype: PearsonType, /, **params: Any) -> FrozenPearson:
    """
    Get a Pearson distribution instance of a specific type.

    Parameters
    ----------
    ptype : PearsonType
        The Pearson distribution type
    **params
        Distribution parameters

    Returns
    -------
    FrozenPearson
        A distribution exposing the frozen scipy.stats interface

    Raises
    ------
    UnsupportedTypeError
        If ``ptype`` is not a supported Pearson type
    TypeError
        If a parameter name is not defined for ``ptype``
    ValueError
        If a parameter is non-finite or violates its constraint, including a
        non-positive ``scale``, or both names for one affine parameter are given
    PrecisionError
        If the bounded support or Type IV shape cannot be resolved in float64
    ConvergenceError
        If Type IV normalization fails
    """
    spec_cls = _SPEC_REGISTRY.get(ptype)
    if spec_cls is None:
        raise UnsupportedTypeError(f"Type {ptype} not yet implemented")
    return build_distribution(spec_cls, **params)
