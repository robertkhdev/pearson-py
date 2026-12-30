"""
Pearson Type V distribution (inverse gamma family).
"""

from typing import Any, ClassVar

import numpy as np
from scipy import stats

from ..core._factory import PearsonType
from ._base import BasePearsonSpec
from ._log_tails import one_sided_log_tail

__all__ = ["Type5Spec"]


class Type5Spec(BasePearsonSpec):
    """
    Pearson Type V distribution specification.

    This is the inverse gamma family with heavy right tail.

    Parameters
    ----------
    m : float
        Shape parameter (m > 0)
    beta : float
        Scale parameter (beta > 0)
    loc : float
        Location parameter (shifts support to (loc, ∞))
    """

    kind: ClassVar[PearsonType] = PearsonType.V
    scipy_shapes: ClassVar[tuple[str, ...]] = ("m",)
    scipy_scale_param: ClassVar[str] = "beta"
    parameters: ClassVar[tuple[dict[str, Any], ...]] = (
        {"name": "m", "constraint": "positive", "finite": True, "default": 5.0},
        {"name": "beta", "constraint": "positive", "finite": True, "default": 1.0},
        {"name": "loc", "constraint": None, "finite": True, "default": 0.0},
    )

    def __init__(self, *, m: float = 5.0, beta: float = 1.0, loc: float = 0.0):
        """
        Initialize Type V distribution specification.

        Parameters
        ----------
        m : float, optional
            Shape parameter, default 5.0
        beta : float, optional
            Scale parameter, default 1.0
        loc : float, optional
            Location parameter, default 0.0
        """
        if m <= 0:
            raise ValueError("Shape parameter 'm' must be positive")
        if beta <= 0:
            raise ValueError("Scale parameter 'beta' must be positive")

        super().__init__(m=m, beta=beta, loc=loc)
        self.m = m
        self.beta = beta
        self.loc = loc

    def pdf(self, x: float) -> float:
        """Probability density function."""
        return float(stats.invgamma.pdf(x, self.m, scale=self.beta, loc=self.loc))

    def pdf_vec(self, x):
        """Vectorized probability density function."""
        return stats.invgamma.pdf(x, self.m, scale=self.beta, loc=self.loc)

    def cdf(self, x: float) -> float:
        """Cumulative distribution function."""
        return float(stats.invgamma.cdf(x, self.m, scale=self.beta, loc=self.loc))

    def cdf_vec(self, x):
        """Vectorized cumulative distribution function."""
        return stats.invgamma.cdf(x, self.m, scale=self.beta, loc=self.loc)

    def ppf(self, q: float) -> float:
        """Percent point function (inverse CDF)."""
        return float(stats.invgamma.ppf(q, self.m, scale=self.beta, loc=self.loc))

    def ppf_vec(self, q):
        """Vectorized percent point function."""
        return stats.invgamma.ppf(q, self.m, scale=self.beta, loc=self.loc)

    def logpdf(self, x: float) -> float:
        """Log probability density function."""
        return float(stats.invgamma.logpdf(x, self.m, scale=self.beta, loc=self.loc))

    def logpdf_vec(self, x):
        """Vectorized log probability density function."""
        return stats.invgamma.logpdf(x, self.m, scale=self.beta, loc=self.loc)

    def sf(self, x: float) -> float:
        """Survival function."""
        return float(stats.invgamma.sf(x, self.m, scale=self.beta, loc=self.loc))

    def sf_vec(self, x):
        """Vectorized survival function."""
        return stats.invgamma.sf(x, self.m, scale=self.beta, loc=self.loc)

    def isf(self, q: float) -> float:
        """Inverse survival function."""
        return float(stats.invgamma.isf(q, self.m, scale=self.beta, loc=self.loc))

    def isf_vec(self, q):
        """Vectorized inverse survival function."""
        return stats.invgamma.isf(q, self.m, scale=self.beta, loc=self.loc)

    def entropy(self) -> float:
        """Differential entropy."""
        return float(stats.invgamma.entropy(self.m, scale=self.beta, loc=self.loc))

    def rvs(self, size=None, random_state=None):
        """Random variates."""
        return stats.invgamma.rvs(
            self.m, scale=self.beta, loc=self.loc, size=size, random_state=random_state
        )

    def logcdf(self, x):
        """Evaluate logcdf directly in log space."""
        return float(self.logcdf_vec(x))

    def logcdf_vec(self, x):
        return one_sided_log_tail(x, (self.m,), self.loc, self.beta, inverse=True, survival=False)

    def logsf(self, x):
        """Evaluate logsf directly in log space."""
        return float(self.logsf_vec(x))

    def logsf_vec(self, x):
        return one_sided_log_tail(x, (self.m,), self.loc, self.beta, inverse=True, survival=True)

    def mean(self) -> float:
        """Mean of the distribution."""
        if self.m <= 1:
            return np.inf
        return self.loc + self.beta / (self.m - 1)

    def var(self) -> float:
        """Variance of the distribution."""
        if self.m <= 2:
            return np.inf
        return self.beta**2 / ((self.m - 1) ** 2 * (self.m - 2))

    def skew(self) -> float:
        """Skewness of the distribution."""
        if self.m <= 3:
            return np.nan
        # Skewness of Inverse Gamma is positive: 4 * sqrt(m-2) / (m-3)
        return 4 * np.sqrt(self.m - 2) / (self.m - 3)

    def kurt(self) -> float:
        """Kurtosis of the distribution (Pearson's kurtosis)."""
        if self.m <= 4:
            return np.nan
        return 3 + (30 * self.m - 66) / ((self.m - 3) * (self.m - 4))

    def _get_support(self) -> tuple[float, float]:
        """Get the support of the distribution."""
        return (self.loc, np.inf)

    @classmethod
    def from_moments(cls, mean: float, var: float, skew: float, kurt: float) -> "Type5Spec":
        """
        Create Type V spec from moments using exact relationships.

        Type V (Inverse Gamma) has positive skewness.
        Skewness = 4 * sqrt(m-2) / (m-3)
        """
        if skew <= 0:
            raise ValueError("Type V requires positive skewness")

        # Exact solution for m from skewness
        # g = skew/4
        # m = (6g^2 + 1 + sqrt(4g^2 + 1)) / (2g^2)
        g = skew / 4.0
        g2 = g * g
        m = (6 * g2 + 1 + np.sqrt(4 * g2 + 1)) / (2 * g2)

        # From variance relationship:
        # var = beta^2 / ((m-1)^2 * (m-2))
        # beta = sqrt(var * (m-1)^2 * (m-2))
        beta = np.sqrt(var * (m - 1) ** 2 * (m - 2))

        # Location from mean
        # mean = loc + beta/(m-1)
        # loc = mean - beta/(m-1)
        loc = mean - beta / (m - 1)

        return cls(m=m, beta=beta, loc=loc)

    def to_scipy_params(self) -> tuple[str, dict[str, Any]]:
        """Convert to SciPy invgamma parameters."""
        # SciPy invgamma: pdf(x, a, loc, scale)
        # where a=shape, scale=scale parameter
        # Our parameterization: m=shape, beta=scale, loc=location
        return "invgamma", {"a": self.m, "scale": self.beta, "loc": self.loc}

    def validate_params(self) -> None:
        """Validate Type V parameters."""
        m = self.m
        beta = self.beta

        if m <= 0:
            raise ValueError("Type V shape parameter m must be positive")
        if beta <= 0:
            raise ValueError("Type V scale parameter beta must be positive")
