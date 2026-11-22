"""
Moment-to-parameter conversion functions.
"""

import functools
import math

from ..exceptions import MomentDomainError

__all__ = ["pearson_coefficients_from_variance"]


def _validate_moments(mean: float, var: float, skew: float, kurt: float) -> None:
    """Reject moment inputs that lie outside the Pearson domain.

    Raises
    ------
    MomentDomainError
        If any moment is NaN or infinite, or if ``var`` is not strictly
        positive.
    """
    # Variance is checked first so degenerate inputs (e.g. sample moments of
    # constant data, where skew is NaN but var == 0) get the actionable error.
    if not math.isfinite(var):
        raise MomentDomainError(f"Moment 'var' must be finite, got {var!r}")
    if var <= 0:
        raise MomentDomainError(f"Variance must be positive, got {var!r}")
    for name, value in (("mean", mean), ("skew", skew), ("kurt", kurt)):
        if not math.isfinite(value):
            raise MomentDomainError(f"Moment {name!r} must be finite, got {value!r}")


def check_moment_bounds(
    bounds: tuple[float, float], support: tuple[float, float], var: float, kind: str
) -> None:
    """Compare known and independently recovered support in standard deviation units."""
    tolerance = 1e-4 * math.sqrt(var)
    for given, implied in zip(bounds, support, strict=True):
        if given == implied:
            continue
        if (
            not (math.isfinite(given) and math.isfinite(implied))
            or abs(given - implied) > tolerance
        ):
            raise MomentDomainError(
                f"bounds {bounds!r} are inconsistent with the support {support!r} "
                f"implied by the moments (Pearson type {kind})"
            )


def pearson_coefficients_from_variance(
    mean_val: float, variance: float, skewness: float, kurtosis: float
) -> dict[str, float]:
    """
    Return the five coefficients of the Pearson log-density derivative.

    Parameters
    ----------
    mean_val : float
        The mean of the distribution
    variance : float
        The variance of the distribution
    skewness : float
        The skewness of the distribution
    kurtosis : float
        The traditional Pearson's kurtosis (beta2, not excess kurtosis)

    Returns
    -------
    dict
        Coefficients of (a1*x + a0) / (b2*x**2 + b1*x + b0)
        {'a1', 'a0', 'b2', 'b1', 'b0'}

    Raises
    ------
    MomentDomainError
        If moments are invalid or the coefficients cannot be represented.
    """
    # A fresh dict per call: callers may mutate the result without
    # corrupting the memoized coefficients.
    a1, a0, b2, b1, b0 = _cached_coefficients(
        float(mean_val), float(variance), float(skewness), float(kurtosis)
    )
    return {"a1": a1, "a0": a0, "b2": b2, "b1": b1, "b0": b0}


@functools.lru_cache(maxsize=128)
def _cached_coefficients(
    mean_val: float, variance: float, skewness: float, kurtosis: float
) -> tuple[float, float, float, float, float]:
    _validate_moments(mean_val, variance, skewness, kurtosis)
    beta1 = skewness * skewness
    beta2 = kurtosis
    if beta2 <= beta1 + 1:
        raise MomentDomainError("Invalid moments: kurtosis must be greater than skewness^2 + 1")

    denominator = 10 * beta2 - 12 * beta1 - 18
    if not math.isfinite(denominator):
        raise MomentDomainError("Moment denominator exceeds float64 range")
    if abs(denominator) < 1e-15:
        raise MomentDomainError("Denominator D is zero, indicating a degenerate case")

    # Scale dimensionless ratios before multiplying by the variance or mean.
    b0_centered = variance * ((4 * beta2 - 3 * beta1) / denominator)
    b1_centered = math.sqrt(variance) * (skewness * ((beta2 + 3) / denominator))
    b2 = (2 * beta2 - 3 * beta1 - 6) / denominator

    shift = mean_val * b2
    a0 = mean_val - b1_centered
    b1 = b1_centered - 2 * shift
    b0 = mean_val * (shift - b1_centered) + b0_centered
    if not all(map(math.isfinite, (a0, b2, b1, b0))) or (b2 == b1 == b0 == 0):
        raise MomentDomainError("Pearson coefficients cannot be represented in float64")

    return (-1.0, a0, b2, b1, b0)
