"""
Type III Pearson distribution (Gamma family).
"""

import math
from typing import Any, ClassVar

import numpy as np
from scipy.stats import gamma
from scipy.stats import gamma as _log_reference

from ..core._factory import PearsonType
from ._base import BasePearsonSpec

__all__ = ["Type3GammaSpec"]


class Type3GammaSpec(BasePearsonSpec):
    """Specification for Pearson Type III (Gamma) distribution."""

    kind: ClassVar[PearsonType] = PearsonType.III
    scipy_shapes: ClassVar[tuple[str, ...]] = ("k",)
    parameters: ClassVar[tuple[dict[str, Any], ...]] = (
        {"name": "k", "constraint": "positive", "finite": True, "default": 2.0},
        {"name": "theta", "constraint": "positive", "finite": True, "default": 1.0},
        {"name": "loc", "constraint": None, "finite": True, "default": 0.0},
    )

    def __init__(self, *, k: float = 2.0, theta: float = 1.0, loc: float = 0.0):
        """
        Initialize Gamma distribution specification.

        Parameters
        ----------
        k : float, optional
            Shape parameter, default 2.0
        theta : float, optional
            Scale parameter, default 1.0
        loc : float, optional
            Location parameter, default 0.0
        """
        if k <= 0:
            raise ValueError("Shape parameter 'k' must be positive")
        if theta <= 0:
            raise ValueError("Scale parameter 'theta' must be positive")

        super().__init__(k=k, theta=theta, loc=loc)
        self.k = k
        self.theta = theta
        self.loc = loc

    def pdf(self, x: float) -> float:
        """Probability density function."""
        return float(gamma.pdf(x, a=self.k, loc=self.loc, scale=self.theta))

    def pdf_vec(self, x):
        """Vectorized probability density function."""
        return gamma.pdf(x, a=self.k, loc=self.loc, scale=self.theta)

    def cdf(self, x: float) -> float:
        """Cumulative distribution function."""
        return float(gamma.cdf(x, a=self.k, loc=self.loc, scale=self.theta))

    def cdf_vec(self, x):
        """Vectorized cumulative distribution function."""
        return gamma.cdf(x, a=self.k, loc=self.loc, scale=self.theta)

    def ppf(self, q: float) -> float:
        """Percent point function (inverse CDF)."""
        return float(gamma.ppf(q, a=self.k, loc=self.loc, scale=self.theta))

    def ppf_vec(self, q):
        """Vectorized percent point function."""
        return gamma.ppf(q, a=self.k, loc=self.loc, scale=self.theta)

    def logpdf(self, x: float) -> float:
        """Log probability density function."""
        return float(gamma.logpdf(x, a=self.k, loc=self.loc, scale=self.theta))

    def logpdf_vec(self, x):
        """Vectorized log probability density function."""
        return gamma.logpdf(x, a=self.k, loc=self.loc, scale=self.theta)

    def sf(self, x: float) -> float:
        """Survival function."""
        return float(gamma.sf(x, a=self.k, loc=self.loc, scale=self.theta))

    def sf_vec(self, x):
        """Vectorized survival function."""
        return gamma.sf(x, a=self.k, loc=self.loc, scale=self.theta)

    def isf(self, q: float) -> float:
        """Inverse survival function."""
        return float(gamma.isf(q, a=self.k, loc=self.loc, scale=self.theta))

    def isf_vec(self, q):
        """Vectorized inverse survival function."""
        return gamma.isf(q, a=self.k, loc=self.loc, scale=self.theta)

    def entropy(self) -> float:
        """Differential entropy."""
        return float(gamma.entropy(a=self.k, loc=self.loc, scale=self.theta))

    def rvs(self, size=None, random_state=None):
        """Random variates."""
        return gamma.rvs(
            a=self.k, loc=self.loc, scale=self.theta, size=size, random_state=random_state
        )

    def logcdf(self, x):
        """Evaluate logcdf directly in log space."""
        return float(_log_reference.logcdf(x, self.k, loc=self.loc, scale=self.theta))

    def logsf(self, x):
        """Evaluate logsf directly in log space."""
        return float(_log_reference.logsf(x, self.k, loc=self.loc, scale=self.theta))

    def mean(self) -> float:
        """Mean of the distribution."""
        return self.loc + self.k * self.theta

    def var(self) -> float:
        """Variance of the distribution."""
        return self.k * self.theta**2

    def skew(self) -> float:
        """Skewness of the distribution."""
        return 2.0 / math.sqrt(self.k)

    def kurt(self) -> float:
        """Kurtosis of the distribution (Pearson's kurtosis)."""
        return 3.0 + 6.0 / self.k

    def _get_support(self) -> tuple[float, float]:
        """Get the support of the distribution."""
        return (self.loc, np.inf)

    @classmethod
    def from_moments(cls, mean: float, var: float, skew: float, kurt: float):
        """
        Create Type III distribution from moments.

        Parameters
        ----------
        mean, var, skew, kurt : float
            The first four moments

        Returns
        -------
        Type3GammaSpec
            Configured distribution instance
        """
        # For Gamma: skew = 2/sqrt(k), kurt = 3 + 6/k
        # Solve for k from skew (or kurt if skew is near zero), then match variance.
        if skew is None or not math.isfinite(skew) or abs(skew) < 1e-12:
            if kurt is None or not math.isfinite(kurt) or kurt <= 3.0:
                raise ValueError("Invalid moments for Type III: skew or kurtosis must define k")
            k = 6.0 / (kurt - 3.0)
        else:
            k = 4.0 / (skew**2)

        if k <= 0 or not math.isfinite(k):
            raise ValueError("Invalid moments for Type III: derived k must be positive")

        theta = math.sqrt(var / k)
        loc = mean - k * theta

        return cls(k=k, theta=theta, loc=loc)
