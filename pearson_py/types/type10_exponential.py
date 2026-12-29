"""
Pearson Type X distribution (exponential).
"""

from typing import Any, ClassVar

import numpy as np
from scipy import stats
from scipy.stats import expon as _log_reference

from ..core._factory import PearsonType
from ._base import BasePearsonSpec

__all__ = ["Type10Spec"]


class Type10Spec(BasePearsonSpec):
    """
    Pearson Type X distribution specification.

    This is the exponential distribution, a special case of Type III.
    Characterized by kurtosis = 9 and skewness = 2.

    Parameters
    ----------
    theta : float
        Scale parameter (theta > 0)
    loc : float
        Location parameter (shifts support to (loc, ∞))
    """

    kind: ClassVar[PearsonType] = PearsonType.X
    scipy_shapes: ClassVar[tuple[str, ...]] = ("theta",)
    scipy_scale_param: ClassVar[str] = "theta"
    parameters: ClassVar[tuple[dict[str, Any], ...]] = (
        {"name": "theta", "constraint": "positive", "finite": True, "default": 1.0},
        {"name": "loc", "constraint": None, "finite": True, "default": 0.0},
    )

    def __init__(self, *, theta: float = 1.0, loc: float = 0.0):
        """
        Initialize Type X (exponential) distribution specification.

        Parameters
        ----------
        theta : float, optional
            Scale parameter, default 1.0
        loc : float, optional
            Location parameter, default 0.0
        """
        if theta <= 0:
            raise ValueError("Scale parameter 'theta' must be positive")

        super().__init__(theta=theta, loc=loc)
        self.theta = theta
        self.loc = loc

    def pdf(self, x: float) -> float:
        """Probability density function."""
        return float(stats.expon.pdf(x, scale=self.theta, loc=self.loc))

    def pdf_vec(self, x):
        """Vectorized probability density function."""
        return stats.expon.pdf(x, scale=self.theta, loc=self.loc)

    def cdf(self, x: float) -> float:
        """Cumulative distribution function."""
        return float(stats.expon.cdf(x, scale=self.theta, loc=self.loc))

    def cdf_vec(self, x):
        """Vectorized cumulative distribution function."""
        return stats.expon.cdf(x, scale=self.theta, loc=self.loc)

    def ppf(self, q: float) -> float:
        """Percent point function (inverse CDF)."""
        return float(stats.expon.ppf(q, scale=self.theta, loc=self.loc))

    def ppf_vec(self, q):
        """Vectorized percent point function."""
        return stats.expon.ppf(q, scale=self.theta, loc=self.loc)

    def logpdf(self, x: float) -> float:
        """Log probability density function."""
        return float(stats.expon.logpdf(x, scale=self.theta, loc=self.loc))

    def logpdf_vec(self, x):
        """Vectorized log probability density function."""
        return stats.expon.logpdf(x, scale=self.theta, loc=self.loc)

    def sf(self, x: float) -> float:
        """Survival function."""
        return float(stats.expon.sf(x, scale=self.theta, loc=self.loc))

    def sf_vec(self, x):
        """Vectorized survival function."""
        return stats.expon.sf(x, scale=self.theta, loc=self.loc)

    def isf(self, q: float) -> float:
        """Inverse survival function."""
        return float(stats.expon.isf(q, scale=self.theta, loc=self.loc))

    def isf_vec(self, q):
        """Vectorized inverse survival function."""
        return stats.expon.isf(q, scale=self.theta, loc=self.loc)

    def entropy(self) -> float:
        """Differential entropy."""
        return float(stats.expon.entropy(scale=self.theta, loc=self.loc))

    def rvs(self, size=None, random_state=None):
        """Random variates."""
        return stats.expon.rvs(scale=self.theta, loc=self.loc, size=size, random_state=random_state)

    def logcdf(self, x):
        """Evaluate logcdf directly in log space."""
        return float(self.logcdf_vec(x))

    def logcdf_vec(self, x):
        return _log_reference.logcdf(x, loc=self.loc, scale=self.theta)

    def logsf(self, x):
        """Evaluate logsf directly in log space."""
        return float(self.logsf_vec(x))

    def logsf_vec(self, x):
        return _log_reference.logsf(x, loc=self.loc, scale=self.theta)

    def mean(self) -> float:
        """Mean of the distribution."""
        return self.loc + self.theta

    def var(self) -> float:
        """Variance of the distribution."""
        return self.theta**2

    def skew(self) -> float:
        """Skewness of the distribution."""
        return 2.0  # Fixed for exponential

    def kurt(self) -> float:
        """Kurtosis of the distribution (Pearson's kurtosis)."""
        return 9.0  # Fixed for exponential

    def _get_support(self) -> tuple[float, float]:
        """Get the support of the distribution."""
        return (self.loc, np.inf)

    @classmethod
    def from_moments(cls, mean: float, var: float, skew: float, kurt: float) -> "Type10Spec":
        """
        Create Type X (exponential) spec from moments.

        For exponential distribution: skew = 2, kurt = 9
        This method checks if moments match exponential and derives parameters.
        """
        # Check if moments are consistent with exponential
        if abs(skew - 2.0) > 1e-6:
            raise ValueError("Type X (exponential) requires skewness = 2")
        if abs(kurt - 9.0) > 1e-6:
            raise ValueError("Type X (exponential) requires kurtosis = 9")

        # For exponential: mean = loc + theta, var = theta^2
        # So: theta = sqrt(var), loc = mean - theta
        theta = np.sqrt(var)
        loc = mean - theta

        return cls(theta=theta, loc=loc)
