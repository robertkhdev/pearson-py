"""
Public API functions for pearson_py package.
"""

from collections.abc import Callable
from typing import Any, Literal

import numpy as np

from .core._classify import classify_type
from .core._factory import PearsonType, build_distribution
from .core._fit import fit_l_moments, fit_maximum_likelihood, fit_method_of_moments
from .core._moments import check_moment_bounds
from .core._reflection import ReflectedDistribution
from .exceptions import MomentDomainError, UnsupportedTypeError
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

__all__ = ["classify_type", "fit", "from_moments", "get_dist"]

ArrayLike = np.ndarray | list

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


def _build_normal_from_moments(
    mean: float, var: float, skew: float, kurt: float, bounds: _Bounds
) -> Any:
    return build_distribution(Type0NormalSpec, loc=mean, scale=np.sqrt(var))


def _build_type1_from_moments(
    mean: float, var: float, skew: float, kurt: float, bounds: _Bounds
) -> Any:
    return build_distribution(Type1BetaSpec.from_moments(mean, var, skew, kurt, bounds=bounds))


def _build_type2_from_moments(
    mean: float, var: float, skew: float, kurt: float, bounds: _Bounds
) -> Any:
    spec = Type2SymmetricBetaSpec.from_moments(mean, var, skew, kurt)
    return build_distribution(Type2SymmetricBetaSpec, m=spec.m, a=spec.a, loc=mean)


def _build_type8_from_moments(
    mean: float, var: float, skew: float, kurt: float, bounds: _Bounds
) -> Any:
    spec = Type8Spec.from_moments(mean, var, skew, kurt)
    return build_distribution(Type8Spec, m=spec.m, a=spec.a, loc=mean)


def _build_type10_from_moments(
    mean: float, var: float, skew: float, kurt: float, bounds: _Bounds
) -> Any:
    # For exponential: theta = sqrt(var), loc = mean - theta
    theta = np.sqrt(var)
    return build_distribution(Type10Spec, theta=theta, loc=mean - theta)


def _build_generic_from_moments(spec_cls: Any) -> Callable[..., Any]:
    def build(mean: float, var: float, skew: float, kurt: float, bounds: _Bounds) -> Any:
        return build_distribution(spec_cls.from_moments(mean, var, skew, kurt))

    return build


_FROM_MOMENTS_BUILDERS: dict[PearsonType, Callable[..., Any]] = {
    ptype: _build_generic_from_moments(spec_cls) for ptype, spec_cls in _SPEC_REGISTRY.items()
}
_FROM_MOMENTS_BUILDERS[PearsonType.NORMAL] = _build_normal_from_moments
_FROM_MOMENTS_BUILDERS[PearsonType.I] = _build_type1_from_moments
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
    bounds: tuple[float, float] | None = None,
) -> Any:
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
        moments already determine the support, so this is a consistency
        check rather than a constraint or truncation: construction fails if
        the implied support differs from ``bounds`` by more than ``1e-4``
        standard deviations. Within that tolerance, Type I adopts the
        supplied endpoints.

    Returns
    -------
    Any
        A distribution exposing the frozen scipy.stats interface

    Raises
    ------
    MomentDomainError
        If any moment is non-finite, ``var <= 0``, the moments fall outside
        the valid Pearson domain or cannot be realized by the classified
        type, or ``bounds`` disagrees with the implied support.
        ``MomentDomainError`` is also a ``ValueError``.
    ValueError
        If ``bounds`` is not a pair of numbers with ``lower < upper``

    Notes
    -----
    ``classify_type`` maps the moment plane onto Types NORMAL, I, II, III,
    IV, V, VI, VII, VIII, and X; the boundary Types IX, XI, and XII are
    absorbed by neighboring regions and are only constructible explicitly
    via ``get_dist``.
    """
    if bounds is not None:
        bounds = _validate_bounds(bounds)
    ptype = classify_type(mean, var, skew, kurt)

    builder = _FROM_MOMENTS_BUILDERS.get(ptype)
    if builder is None:
        raise UnsupportedTypeError(f"Type {ptype} not yet implemented")
    reflect = skew < 0 and ptype in {
        PearsonType.III,
        PearsonType.V,
        PearsonType.VI,
        PearsonType.X,
    }
    try:
        if reflect:
            # The base law is the mirror image, so its bounds hint is too.
            mirrored = None if bounds is None else (2 * mean - bounds[1], 2 * mean - bounds[0])
            dist = ReflectedDistribution(builder(mean, var, -skew, kurt, mirrored), mean)
        else:
            dist = builder(mean, var, skew, kurt, bounds)
    except MomentDomainError:
        raise
    except ValueError as exc:
        # Type-level parameter recovery reports infeasible moments as plain
        # ValueError; present one exception type for moment-domain failures.
        raise MomentDomainError(str(exc)) from exc
    if bounds is not None and ptype != PearsonType.I:
        check_moment_bounds(bounds, dist.support(), var, ptype.name)
    return dist


def fit(
    data: ArrayLike,
    /,
    method: Literal["MM", "MLE", "LMOM"] = "MM",
    *,
    bounds: tuple[float, float] | None = None,
) -> Any:
    """
    Fit a Pearson distribution to data.

    Parameters
    ----------
    data : array_like
        Input data to fit
    method : {"MM", "MLE", "LMOM"}, optional
        Fitting method (default "MM")
        - "MM": Method of moments
        - "MLE": Not implemented; raises UnsupportedTypeError
        - "LMOM": Current method-of-moments fallback, not true L-moment fitting
    bounds : tuple of floats, optional
        Known support, checked against the fitted distribution exactly as in
        ``from_moments``. Sample moments rarely reproduce a known support to
        that precision, so this is mainly useful for verification.

    Returns
    -------
    Any
        A fitted distribution exposing the frozen scipy.stats interface

    Raises
    ------
    ValueError
        If ``data`` is not one-dimensional, has fewer than two observations,
        contains non-finite values, or ``method`` is unknown
    MomentDomainError
        If the sample moments fall outside the valid Pearson domain
    UnsupportedTypeError
        If ``method`` is "MLE" (not implemented)
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 1:
        raise ValueError(
            f"fit requires one-dimensional data, got an array with shape {data.shape}; "
            "flatten it explicitly if all values are one sample"
        )
    if data.size < 2:
        raise ValueError(
            f"fit requires at least 2 observations to estimate moments, got {data.size}"
        )
    if not np.all(np.isfinite(data)):
        raise ValueError("fit requires all observations to be finite (no NaN or inf)")

    if method == "MM":
        mean, var, skew, kurt = fit_method_of_moments(data)
        return from_moments(mean, var, skew, kurt, bounds)
    elif method == "LMOM":
        mean, var, skew, kurt = fit_l_moments(data)
        return from_moments(mean, var, skew, kurt, bounds)
    elif method == "MLE":
        # First classify using method of moments, then do MLE
        mean, var, skew, kurt = fit_method_of_moments(data)
        ptype = classify_type(mean, var, skew, kurt)
        params = fit_maximum_likelihood(data, ptype)
        return get_dist(ptype, **params)
    else:
        raise ValueError(f"Unknown fitting method: {method}")


def get_dist(ptype: PearsonType, /, **params: Any) -> Any:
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
    Any
        A distribution exposing the frozen scipy.stats interface

    Raises
    ------
    UnsupportedTypeError
        If ``ptype`` is not a supported Pearson type
    TypeError
        If a parameter name is not defined for ``ptype``
    ValueError
        If a parameter is non-finite or violates its constraint, including a
        non-positive ``scale``
    """
    spec_cls = _SPEC_REGISTRY.get(ptype)
    if spec_cls is None:
        raise UnsupportedTypeError(f"Type {ptype} not yet implemented")
    if not params:
        params = {param["name"]: param["default"] for param in spec_cls.parameters}
    return build_distribution(spec_cls, **params)
