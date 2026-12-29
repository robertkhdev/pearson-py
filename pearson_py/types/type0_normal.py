"""
Type 0 Pearson distribution (Normal/Gaussian).
"""

from typing import Any, ClassVar

import numpy as np
from scipy.stats import norm

from ..core._factory import PearsonType
from ._base import BasePearsonSpec

__all__ = ["Type0NormalSpec"]


class Type0NormalSpec(BasePearsonSpec):
    """Specification for Pearson Type 0 (Normal) distribution."""

    kind: ClassVar[PearsonType] = PearsonType.NORMAL
    scipy_shapes: ClassVar[tuple[str, ...]] = ()
    parameters: ClassVar[tuple[dict[str, Any], ...]] = (
        {"name": "loc", "constraint": None, "finite": True, "default": 0.0},
        {"name": "scale", "constraint": "positive", "finite": True, "default": 1.0},
    )

    def __init__(self, *, loc: float = 0.0, scale: float = 1.0):
        """
        Initialize Normal distribution specification.

        Parameters
        ----------
        loc : float, optional
            Location parameter (mean), default 0.0
        scale : float, optional
            Scale parameter (standard deviation), default 1.0
        """
        if scale <= 0:
            raise ValueError("Scale parameter must be positive")

        super().__init__(loc=loc, scale=scale)
        self.loc = loc
        self.scale = scale

    def pdf(self, x: float) -> float:
        """Probability density function."""
        return float(norm.pdf(x, loc=self.loc, scale=self.scale))

    def pdf_vec(self, x):
        """Vectorized probability density function."""
        return norm.pdf(x, loc=self.loc, scale=self.scale)

    def cdf(self, x: float) -> float:
        """Cumulative distribution function."""
        return float(norm.cdf(x, loc=self.loc, scale=self.scale))

    def cdf_vec(self, x):
        """Vectorized cumulative distribution function."""
        return norm.cdf(x, loc=self.loc, scale=self.scale)

    def ppf(self, q: float) -> float:
        """Percent point function (inverse CDF)."""
        return float(norm.ppf(q, loc=self.loc, scale=self.scale))

    def ppf_vec(self, q):
        """Vectorized percent point function."""
        return norm.ppf(q, loc=self.loc, scale=self.scale)

    def logpdf(self, x: float) -> float:
        """Log probability density function."""
        return float(norm.logpdf(x, loc=self.loc, scale=self.scale))

    def logpdf_vec(self, x):
        """Vectorized log probability density function."""
        return norm.logpdf(x, loc=self.loc, scale=self.scale)

    def logcdf(self, x):
        """Log CDF without underflow in the lower tail."""
        return norm.logcdf(x, loc=self.loc, scale=self.scale)

    def logsf(self, x):
        """Log survival function without upper-tail cancellation."""
        return norm.logsf(x, loc=self.loc, scale=self.scale)

    logcdf_vec = logcdf
    logsf_vec = logsf

    def sf(self, x: float) -> float:
        """Survival function."""
        return float(norm.sf(x, loc=self.loc, scale=self.scale))

    def sf_vec(self, x):
        """Vectorized survival function."""
        return norm.sf(x, loc=self.loc, scale=self.scale)

    def isf(self, q: float) -> float:
        """Inverse survival function."""
        return float(norm.isf(q, loc=self.loc, scale=self.scale))

    def isf_vec(self, q):
        """Vectorized inverse survival function."""
        return norm.isf(q, loc=self.loc, scale=self.scale)

    def entropy(self) -> float:
        """Differential entropy."""
        return float(norm.entropy(loc=self.loc, scale=self.scale))

    def rvs(self, size=None, random_state=None):
        """Random variates."""
        return norm.rvs(loc=self.loc, scale=self.scale, size=size, random_state=random_state)

    def mean(self) -> float:
        """Mean of the distribution."""
        return self.loc

    def var(self) -> float:
        """Variance of the distribution."""
        return self.scale**2

    def skew(self) -> float:
        """Skewness of the distribution."""
        return 0.0

    def kurt(self) -> float:
        """Kurtosis of the distribution (Pearson's kurtosis)."""
        return 3.0

    def _get_support(self) -> tuple[float, float]:
        """Get the support of the distribution."""
        return (-np.inf, np.inf)
