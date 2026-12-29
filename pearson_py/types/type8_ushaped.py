"""
Pearson Type VIII distribution (U-shaped, density infinite at bounds).
"""

from typing import Any, ClassVar

import numpy as np
from scipy import stats

from ..core._classify import DEFAULT_TOLERANCE
from ..core._factory import PearsonType
from ._base import BasePearsonSpec
from ._beta_numerics import (
    map_standardized_beta_quantile_to_support,
    physical_beta_density,
    physical_beta_isf,
    physical_beta_probability,
    stable_beta_ppf_standardized,
    warn_unstable_beta_evaluation,
)

__all__ = ["Type8Spec"]


class Type8Spec(BasePearsonSpec):
    """
    Pearson Type VIII distribution specification.

    The density is infinite at the bounds for m < 1 and uniform at m = 1.

    Parameters
    ----------
    m : float
        Shape parameter (0 < m <= 1, uniform at m = 1)
    a : float
        Half-width parameter (a > 0), support is [-a, a]
    """

    kind: ClassVar[PearsonType] = PearsonType.VIII
    scipy_shapes: ClassVar[tuple[str, ...]] = ("m",)
    # Half-width 'a' maps to the SciPy scale parameter rather than a shape.
    scipy_scale_param: ClassVar[str] = "a"
    parameters: ClassVar[tuple[dict[str, Any], ...]] = (
        {"name": "m", "constraint": "0 < m <= 1", "finite": True, "default": 0.5},
        {"name": "a", "constraint": "positive", "finite": True, "default": 1.0},
    )

    def __init__(self, *, m: float = 0.5, a: float = 1.0):
        """
        Initialize Type VIII distribution specification.

        Parameters
        ----------
        m : float, optional
            Shape parameter (0 < m <= 1, uniform at m = 1), default 0.5
        a : float, optional
            Half-width parameter, default 1.0
        """
        if m <= 0 or m > 1.0:
            raise ValueError("Shape parameter 'm' must be in (0, 1]")
        if a <= 0:
            raise ValueError("Half-width parameter 'a' must be positive")

        super().__init__(m=m, a=a)
        self.m = m
        self.a = a
        self._unstable_eval_warned = False

    def _warn_unstable_evaluation(self, context: str, detail: str) -> None:
        warn_unstable_beta_evaluation(
            self,
            f"Type VIII {context}",
            f"m={self.m}; a={self.a}; {detail}",
        )

    def pdf(self, x: float) -> float:
        """Probability density function."""
        return float(
            physical_beta_density(self.m, self.m, x, -self.a, 2 * self.a, self.a, logarithmic=False)
        )

    def pdf_vec(self, x):
        """Vectorized probability density function."""
        return physical_beta_density(
            self.m, self.m, x, -self.a, 2 * self.a, self.a, logarithmic=False
        )

    def cdf(self, x: float) -> float:
        """Evaluate the physical cumulative probability stably."""
        return physical_beta_probability(
            self.m, self.m, x, -self.a, 2 * self.a, survival=False, small_shape_hint=False
        )

    def cdf_vec(self, x):
        """Vectorized cumulative distribution function."""
        x_arr = np.asarray(x, dtype=float)
        return np.vectorize(lambda xi: self.cdf(float(xi)), otypes=[float])(x_arr)

    def ppf(self, q: float) -> float:
        """Percent point function (inverse CDF)."""
        q = float(q)
        if not 0.0 <= q <= 1.0:  # also rejects NaN
            return float("nan")
        z = stable_beta_ppf_standardized(
            self.m,
            self.m,
            q,
        )
        return map_standardized_beta_quantile_to_support(
            self.m,
            self.m,
            float(q),
            z,
            -self.a,
            2 * self.a,
            warn=lambda detail: self._warn_unstable_evaluation("PPF", detail),
        )

    def ppf_vec(self, q):
        """Vectorized percent point function."""
        q_arr = np.asarray(q, dtype=float)
        return np.vectorize(lambda qi: self.ppf(float(qi)), otypes=[float])(q_arr)

    def logpdf(self, x: float) -> float:
        """Log probability density function."""
        return float(
            physical_beta_density(self.m, self.m, x, -self.a, 2 * self.a, self.a, logarithmic=True)
        )

    def logpdf_vec(self, x):
        """Vectorized log probability density function."""
        return physical_beta_density(
            self.m, self.m, x, -self.a, 2 * self.a, self.a, logarithmic=True
        )

    def sf(self, x: float) -> float:
        """Evaluate the physical survival probability stably."""
        return physical_beta_probability(
            self.m, self.m, x, -self.a, 2 * self.a, survival=True, small_shape_hint=False
        )

    def sf_vec(self, x):
        """Vectorized survival function."""
        x_arr = np.asarray(x, dtype=float)
        return np.vectorize(lambda xi: self.sf(float(xi)), otypes=[float])(x_arr)

    def isf(self, q: float) -> float:
        """Invert the direct physical survival function."""
        return physical_beta_isf(
            self.m,
            self.m,
            q,
            -self.a,
            2 * self.a,
            small_shape_hint=False,
            warn=lambda detail: self._warn_unstable_evaluation("ISF", detail),
        )

    def isf_vec(self, q):
        """Vectorized inverse survival function."""
        q_arr = np.asarray(q, dtype=float)
        return np.vectorize(lambda qi: self.isf(float(qi)), otypes=[float])(q_arr)

    def entropy(self) -> float:
        """Differential entropy."""
        return float(stats.beta.entropy(self.m, self.m) + np.log(2 * self.a))

    def rvs(self, size=None, random_state=None):
        """Random variates."""
        z = stats.beta.rvs(self.m, self.m, size=size, random_state=random_state)
        return -self.a + 2 * self.a * z

    def logcdf(self, x):
        return physical_beta_probability(
            self.m, self.m, x, -self.a, 2 * self.a, survival=False, logarithmic=True
        )

    def logsf(self, x):
        return physical_beta_probability(
            self.m, self.m, x, -self.a, 2 * self.a, survival=True, logarithmic=True
        )

    def mean(self) -> float:
        """Mean of the distribution."""
        return 0.0

    def var(self) -> float:
        """Variance of the distribution."""
        return self.a * (self.a / (2 * self.m + 1))

    def skew(self) -> float:
        """Skewness of the distribution."""
        return 0.0  # Symmetric distribution

    def kurt(self) -> float:
        """Kurtosis of the distribution (Pearson's kurtosis)."""
        # Exact formula for symmetric beta with shape m
        return 3.0 * (2 * self.m + 1) / (2 * self.m + 3)

    def _get_support(self) -> tuple[float, float]:
        """Get the support of the distribution."""
        return (-self.a, self.a)

    @classmethod
    def from_moments(cls, mean: float, var: float, skew: float, kurt: float) -> "Type8Spec":
        """
        Create Type VIII spec from moments.

        Type VIII is symmetric (skew = 0) with kurtosis in (1, 1.8],
        where the boundary at 1.8 is the uniform distribution.
        """
        if abs(skew) > DEFAULT_TOLERANCE:
            raise ValueError("Type VIII requires zero skewness (symmetric)")
        if kurt > 1.8 + DEFAULT_TOLERANCE:
            raise ValueError("Type VIII requires kurtosis <= 1.8")
        if kurt <= 1.0:
            raise ValueError("Type VIII requires kurtosis > 1.0")

        if kurt >= 1.8 - DEFAULT_TOLERANCE:
            m = 1.0
        else:
            m = 3.0 * (1.0 - kurt) / (2.0 * (kurt - 3.0))

        # a from variance
        # var = a^2 / (2m+1)
        # a = sqrt(var * (2m+1))
        a = np.sqrt(var) * np.sqrt(2.0 * m + 1.0)

        return cls(m=m, a=a)
