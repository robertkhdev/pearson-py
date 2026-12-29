"""
Pearson Type VI distribution (Beta prime / F-distribution family).
"""

from typing import Any, ClassVar

import numpy as np
from scipy import stats

from ..core._factory import PearsonType
from ..core._moments import pearson_coefficients_from_variance
from ._base import BasePearsonSpec
from ._log_tails import one_sided_log_tail

__all__ = ["Type6Spec"]


class Type6Spec(BasePearsonSpec):
    """
    Pearson Type VI distribution specification.

    This is the Beta-prime (or F-distribution) family.

    Parameters
    ----------
    m : float
        First shape parameter (m > 0)
    n : float
        Second shape parameter (n > 0)
    theta : float
        Scale parameter (theta > 0)
    loc : float
        Location parameter (shifts support to (loc, ∞))
    """

    kind: ClassVar[PearsonType] = PearsonType.VI
    scipy_shapes: ClassVar[tuple[str, ...]] = ("m", "n")
    scipy_scale_param: ClassVar[str] = "theta"
    parameters: ClassVar[tuple[dict[str, Any], ...]] = (
        {"name": "m", "constraint": "positive", "finite": True, "default": 2.0},
        {"name": "n", "constraint": "positive", "finite": True, "default": 2.0},
        {"name": "theta", "constraint": "positive", "finite": True, "default": 1.0},
        {"name": "loc", "constraint": None, "finite": True, "default": 0.0},
    )

    def __init__(self, *, m: float = 2.0, n: float = 2.0, theta: float = 1.0, loc: float = 0.0):
        """
        Initialize Type VI distribution specification.

        Parameters
        ----------
        m : float, optional
            First shape parameter, default 2.0
        n : float, optional
            Second shape parameter, default 2.0
        theta : float, optional
            Scale parameter, default 1.0
        loc : float, optional
            Location parameter, default 0.0
        """
        if m <= 0:
            raise ValueError("Shape parameter 'm' must be positive")
        if n <= 0:
            raise ValueError("Shape parameter 'n' must be positive")
        if theta <= 0:
            raise ValueError("Scale parameter 'theta' must be positive")

        super().__init__(m=m, n=n, theta=theta, loc=loc)
        self.m = m
        self.n = n
        self.theta = theta
        self.loc = loc

    def _endpoint_density(self) -> float:
        if self.m < 1:
            return np.inf
        return self.n / self.theta if self.m == 1 else 0.0

    def pdf(self, x: float) -> float:
        """Probability density function."""
        if x == self.loc:
            return self._endpoint_density()
        if x < self.loc:
            return 0.0
        y = (x - self.loc) / self.theta
        return float(stats.betaprime.pdf(y, self.m, self.n) / self.theta)

    def pdf_vec(self, x):
        """Vectorized probability density function."""
        # betaprime.pdf is 0 for y < 0, so we just need to handle the transform
        y = (x - self.loc) / self.theta
        return np.where(
            y == 0, self._endpoint_density(), stats.betaprime.pdf(y, self.m, self.n) / self.theta
        )

    def cdf(self, x: float) -> float:
        """Cumulative distribution function."""
        if x <= self.loc:
            return 0.0
        y = (x - self.loc) / self.theta
        return float(stats.betaprime.cdf(y, self.m, self.n))

    def cdf_vec(self, x):
        """Vectorized cumulative distribution function."""
        y = (x - self.loc) / self.theta
        return stats.betaprime.cdf(y, self.m, self.n)

    def ppf(self, q: float) -> float:
        """Percent point function (inverse CDF)."""
        return float(self.loc + self.theta * stats.betaprime.ppf(q, self.m, self.n))

    def ppf_vec(self, q):
        """Vectorized percent point function."""
        return self.loc + self.theta * stats.betaprime.ppf(q, self.m, self.n)

    def logpdf(self, x: float) -> float:
        """Log probability density function."""
        if x == self.loc:
            density = self._endpoint_density()
            return float(np.log(density)) if density else -np.inf
        if x < self.loc:
            return float("-inf")
        y = (x - self.loc) / self.theta
        return float(stats.betaprime.logpdf(y, self.m, self.n) - np.log(self.theta))

    def logpdf_vec(self, x):
        """Vectorized log probability density function."""
        y = (x - self.loc) / self.theta
        return np.where(
            y == 0,
            self.logpdf(self.loc),
            stats.betaprime.logpdf(y, self.m, self.n) - np.log(self.theta),
        )

    def sf(self, x: float) -> float:
        """Survival function."""
        if x <= self.loc:
            return 1.0
        y = (x - self.loc) / self.theta
        return float(stats.betaprime.sf(y, self.m, self.n))

    def sf_vec(self, x):
        """Vectorized survival function."""
        y = (x - self.loc) / self.theta
        return stats.betaprime.sf(y, self.m, self.n)

    def isf(self, q: float) -> float:
        """Inverse survival function."""
        return float(self.loc + self.theta * stats.betaprime.isf(q, self.m, self.n))

    def isf_vec(self, q):
        """Vectorized inverse survival function."""
        return self.loc + self.theta * stats.betaprime.isf(q, self.m, self.n)

    def entropy(self) -> float:
        """Differential entropy."""
        return float(stats.betaprime.entropy(self.m, self.n) + np.log(self.theta))

    def rvs(self, size=None, random_state=None):
        """Random variates."""
        return self.loc + self.theta * stats.betaprime.rvs(
            self.m, self.n, size=size, random_state=random_state
        )

    def logcdf(self, x):
        """Evaluate logcdf directly in log space."""
        return float(self.logcdf_vec(x))

    def logcdf_vec(self, x):
        return one_sided_log_tail(x, (self.m, self.n), self.loc, self.theta, survival=False)

    def logsf(self, x):
        """Evaluate logsf directly in log space."""
        return float(self.logsf_vec(x))

    def logsf_vec(self, x):
        return one_sided_log_tail(x, (self.m, self.n), self.loc, self.theta, survival=True)

    def mean(self) -> float:
        """Mean of the distribution."""
        if self.n <= 1:
            return np.inf
        return self.loc + self.theta * self.m / (self.n - 1)

    def var(self) -> float:
        """Variance of the distribution."""
        if self.n <= 2:
            return np.inf
        return self.theta**2 * self.m * (self.m + self.n - 1) / ((self.n - 1) ** 2 * (self.n - 2))

    def skew(self) -> float:
        """Skewness of the distribution."""
        if self.n <= 3:
            return np.nan
        numerator = 2 * (2 * self.m + self.n - 1) * np.sqrt(self.n - 2)
        denominator = (self.n - 3) * np.sqrt(self.m * (self.m + self.n - 1))
        return numerator / denominator

    def kurt(self) -> float:
        """Kurtosis of the distribution (Pearson's kurtosis)."""
        if self.n <= 4:
            return np.nan

        # For the standardized beta-prime Stein kernel, the third and
        # fourth moments give beta2 = 3*(n-2 + (n-3)*skew**2/2)/(n-4).
        # Form the excess directly to avoid subtracting large raw powers.
        return 3.0 + 6.0 / (self.n - 4) + 1.5 * ((self.n - 3) / (self.n - 4)) * self.skew() ** 2

    def _get_support(self) -> tuple[float, float]:
        """Get the support of the distribution."""
        return (self.loc, np.inf)

    @classmethod
    def from_moments(cls, mean: float, var: float, skew: float, kurt: float) -> "Type6Spec":
        """
        Create Type VI spec from moments using exact Pearson system coefficients.
        """
        if skew <= 0:
            raise ValueError(
                "Type VI requires positive skewness (for standard Beta Prime parameterization)"
            )

        # 1. Get Pearson DE coefficients
        # (b0 + b1*x + b2*x^2) f' = (a0 + a1*x) f
        # Center before solving to avoid cancellation at large absolute means.
        params = pearson_coefficients_from_variance(0.0, var, skew, kurt)

        b0 = params["b0"]
        b1 = params["b1"]
        b2 = params["b2"]

        # 2. Find roots of b2*x^2 + b1*x + b0 = 0
        # These roots define the support boundaries (or singular points)
        delta = b1**2 - 4 * b2 * b0
        if delta < 0:
            # Should not happen for Type VI (roots are real)
            raise ValueError(
                "Complex roots detected - this moments set corresponds to Type IV, not Type VI"
            )

        # For positive skew, b1 and b2 are positive. The larger root
        # is the support location, the smaller is location minus theta.
        # Rationalize the larger root: b1 and sqrt(delta) almost agree
        # on approach to the gamma boundary. Their direct subtraction
        # loses the very displacement that determines the first shape.
        sqrt_delta = np.sqrt(delta)
        centered_loc = -2.0 * (b0 / (b1 + sqrt_delta))
        theta = sqrt_delta / b2

        # 3. Recover m and n
        # We have mean = loc + theta * m / (n-1)
        # And var = theta^2 * m(m+n-1) / ((n-1)^2(n-2))

        # k = (mean - loc) / theta = m / (n-1)
        # m = k(n-1)

        k = -centered_loc / theta

        # sigma^2 = theta^2 * k(k+1) / (n-2)
        # n = 2 + theta^2 * k(k+1) / var

        n = 2.0 + (theta**2 * k * (k + 1.0)) / var
        m = k * (n - 1.0)

        return cls(m=m, n=n, theta=theta, loc=mean + centered_loc)
