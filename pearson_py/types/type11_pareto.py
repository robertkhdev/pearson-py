"""
Pearson Type XI distribution (Pareto tail, infinite kurtosis).
"""

import math
from typing import Any, ClassVar

import numpy as np
from scipy import stats
from scipy.stats import lomax as _log_reference

from ..core._factory import PearsonType
from ._base import BasePearsonSpec

__all__ = ["Type11Spec"]


class Type11Spec(BasePearsonSpec):
    """
    Pearson Type XI distribution specification.

    This distribution has a Pareto-like tail with infinite kurtosis.

    Parameters
    ----------
    m : float
        Shape parameter (m > 1; variance is finite when m > 2)
    b : float
        Scale parameter (b > 0)
    loc : float
        Location parameter (shifts support to (loc, ∞))
    """

    scipy_scale_param = "b"
    kind: ClassVar[PearsonType] = PearsonType.XI
    scipy_shapes: ClassVar[tuple[str, ...]] = ("m",)
    parameters: ClassVar[tuple[dict[str, Any], ...]] = (
        {"name": "m", "constraint": "m > 1", "finite": True, "default": 1.5},
        {"name": "b", "constraint": "positive", "finite": True, "default": 1.0},
        {"name": "loc", "constraint": None, "finite": True, "default": 0.0},
    )

    def __init__(self, *, m: float = 1.5, b: float = 1.0, loc: float = 0.0):
        """
        Initialize Type XI distribution specification.

        Parameters
        ----------
        m : float, optional
            Shape parameter (m > 1), default 1.5
        b : float, optional
            Scale parameter, default 1.0
        loc : float, optional
            Location parameter, default 0.0
        """
        if m <= 1:
            raise ValueError("Shape parameter 'm' must be greater than 1")
        if b <= 0:
            raise ValueError("Scale parameter 'b' must be positive")

        super().__init__(m=m, b=b, loc=loc)
        self.m = m
        self.b = b
        self.loc = loc

    def pdf(self, x: float) -> float:
        """Probability density function."""
        if x < self.loc:
            return 0.0

        # log1p preserves the decay even when 1 + z rounds to 1.
        z = (x - self.loc) / self.b
        return float(np.exp(math.log(self.m) - math.log(self.b) - (self.m + 1) * math.log1p(z)))

    def pdf_vec(self, x: np.ndarray) -> np.ndarray:
        """Vectorized probability density function."""
        # A positive power in the denominator can overflow before division.
        z = (np.asarray(x, dtype=float) - self.loc) / self.b
        with np.errstate(over="ignore", under="ignore"):
            log_pdf = (
                math.log(self.m) - math.log(self.b) - (self.m + 1) * np.log1p(np.maximum(z, 0))
            )
            return np.where(z < 0, 0.0, np.exp(log_pdf))

    def cdf(self, x: float) -> float:
        """Cumulative distribution function."""
        return float(stats.lomax.cdf(x, self.m, loc=self.loc, scale=self.b))

    def cdf_vec(self, x: np.ndarray) -> np.ndarray:
        """Vectorized cumulative distribution function."""
        return stats.lomax.cdf(x, self.m, loc=self.loc, scale=self.b)

    def ppf(self, q: float) -> float:
        """Percent point function (inverse CDF)."""
        return float(stats.lomax.ppf(q, self.m, loc=self.loc, scale=self.b))

    def ppf_vec(self, q: np.ndarray) -> np.ndarray:
        """Vectorized percent point function."""
        return stats.lomax.ppf(q, self.m, loc=self.loc, scale=self.b)

    def logpdf(self, x):
        """Evaluate logpdf directly in log space."""
        return float(self.logpdf_vec(x))

    def logpdf_vec(self, x):
        return _log_reference.logpdf(x, self.m, loc=self.loc, scale=self.b)

    def logcdf(self, x):
        """Evaluate logcdf directly in log space."""
        return float(self.logcdf_vec(x))

    def logcdf_vec(self, x):
        return _log_reference.logcdf(x, self.m, loc=self.loc, scale=self.b)

    def logsf(self, x):
        """Evaluate logsf directly in log space."""
        return float(self.logsf_vec(x))

    def logsf_vec(self, x):
        return _log_reference.logsf(x, self.m, loc=self.loc, scale=self.b)

    def sf(self, x):
        """Stable Lomax sf."""
        return float(self.sf_vec(x))

    def sf_vec(self, x):
        return _log_reference.sf(x, self.m, loc=self.loc, scale=self.b)

    def isf(self, x):
        """Stable Lomax isf."""
        return float(self.isf_vec(x))

    def isf_vec(self, x):
        return _log_reference.isf(x, self.m, loc=self.loc, scale=self.b)

    def entropy(self):
        """Stable Lomax entropy."""
        return float(_log_reference.entropy(self.m, loc=self.loc, scale=self.b))

    def mean(self) -> float:
        """Mean of the distribution."""
        if self.m <= 1:
            return np.inf
        return self.loc + self.b / (self.m - 1)

    def var(self) -> float:
        """Variance of the distribution."""
        if self.m <= 2:
            return np.inf
        return self.b**2 * self.m / ((self.m - 1) ** 2 * (self.m - 2))

    def skew(self) -> float:
        """Skewness of the distribution."""
        if self.m <= 3:
            return np.nan
        # Skewness of Lomax(m)
        num = 2 * (self.m + 1) * np.sqrt(self.m - 2)
        den = (self.m - 3) * np.sqrt(self.m)
        return num / den

    def kurt(self) -> float:
        """Kurtosis of the distribution (Pearson's kurtosis)."""
        if self.m <= 4:
            return np.inf
        # Excess kurtosis of Lomax(m)
        # 6(m^3 + m^2 - 6m - 2) / (m(m-3)(m-4))
        num = 6 * (self.m**3 + self.m**2 - 6 * self.m - 2)
        den = self.m * (self.m - 3) * (self.m - 4)
        return num / den + 3.0

    def _get_support(self) -> tuple[float, float]:
        """Get the support of the distribution."""
        return (self.loc, np.inf)

    @classmethod
    def from_moments(cls, mean: float, var: float, skew: float, kurt: float) -> "Type11Spec":
        """
        Create Type XI spec from moments.

        Type XI (Lomax) requires skewness > 2 for finite moments up to 3rd order.
        """
        if skew <= 2:
            raise ValueError("Type XI (Pareto/Lomax) requires skewness > 2 for finite moments.")

        # Solve for m using skewness
        # skew^2 = 4(m+1)^2(m-2) / ((m-3)^2 * m)
        # Cubic equation: (g^2 - 4)m^3 - 6g^2 m^2 + (9g^2 + 12)m + 8 = 0
        # where g = skew

        g2 = skew**2
        coeffs = [g2 - 4, -6 * g2, 9 * g2 + 12, 8]
        roots = np.roots(coeffs)

        # Filter for real roots > 3
        valid_m = []
        for r in roots:
            if np.isreal(r) and r.real > 3:
                valid_m.append(r.real)

        if not valid_m:
            raise ValueError(f"Could not find valid shape parameter m > 3 for skewness {skew}")

        m = valid_m[0]

        # Solve for b using variance
        # var = b^2 * m / ((m-1)^2 * (m-2))
        # b = sqrt(var * (m-1)^2 * (m-2) / m)
        b = np.sqrt(var * (m - 1) ** 2 * (m - 2) / m)

        # Solve for loc using mean
        # mean = loc + b/(m-1)
        # loc = mean - b/(m-1)
        loc = mean - b / (m - 1)

        return cls(m=m, b=b, loc=loc)
