"""Standard-deviation-parameterized wrapper for moment-to-parameter conversion."""

import math

from pearson_py.core._moments import pearson_coefficients_from_variance as _from_variance
from pearson_py.exceptions import MomentDomainError

__all__ = ["pearson_coefficients_from_stddev"]


def pearson_coefficients_from_stddev(
    mean_val: float, std_dev: float, skewness: float, kurtosis: float
) -> dict[str, float]:
    """Return Pearson differential-equation coefficients using a standard deviation.

    Supply a positive standard deviation and Pearson kurtosis (3 for a normal
    distribution). The result gives the log-density derivative as
    (a1*x + a0) / (b2*x**2 + b1*x + b0).
    Raises MomentDomainError if an input is nonfinite, the squared standard
    deviation is outside the positive float64 range, or conversion fails.
    """
    std_dev = float(std_dev)
    if not math.isfinite(std_dev) or std_dev <= 0:
        raise MomentDomainError("Standard deviation (std_dev) must be finite and positive.")
    variance = std_dev * std_dev
    if not 0 < variance < math.inf:
        raise MomentDomainError(
            "std_dev squared must be representable as a positive finite variance."
        )
    return _from_variance(mean_val, variance, skewness, kurtosis)
