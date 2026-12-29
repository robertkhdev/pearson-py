"""
Type II Pearson distribution (Symmetric Beta).
"""

from typing import Any, ClassVar

import numpy as np
from scipy import stats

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

__all__ = ["Type2SymmetricBetaSpec"]


class Type2SymmetricBetaSpec(BasePearsonSpec):
    """Specification for Pearson Type II (Symmetric Beta) distribution."""

    kind: ClassVar[PearsonType] = PearsonType.II
    scipy_scale_param: ClassVar[str] = "a"
    parameters: ClassVar[tuple[dict[str, Any], ...]] = (
        {"name": "m", "constraint": "positive", "finite": True, "default": 1.0},
        {"name": "a", "constraint": "positive", "finite": True, "default": 1.0},
    )

    def __init__(self, *, m: float = 1.0, a: float = 1.0):
        if m <= 0:
            raise ValueError("Shape parameter 'm' must be positive")
        if a <= 0:
            raise ValueError("Scale parameter 'a' must be positive")

        super().__init__(m=m, a=a)
        self.m = m
        self.a = a
        self._unstable_eval_warned = False

    def _warn_unstable_evaluation(self, context: str, detail: str) -> None:
        warn_unstable_beta_evaluation(
            self,
            f"Type II {context}",
            f"m={self.m}; a={self.a}; {detail}",
        )

    def pdf(self, x: float) -> float:
        """Probability density function."""
        return float(
            physical_beta_density(
                self.m + 1, self.m + 1, x, -self.a, 2 * self.a, self.a, logarithmic=False
            )
        )

    def pdf_vec(self, x):
        """Vectorized probability density function."""
        return physical_beta_density(
            self.m + 1, self.m + 1, x, -self.a, 2 * self.a, self.a, logarithmic=False
        )

    def cdf(self, x: float) -> float:
        """Evaluate the physical cumulative probability stably."""
        return physical_beta_probability(
            self.m + 1.0,
            self.m + 1.0,
            x,
            -self.a,
            2 * self.a,
            survival=False,
            small_shape_hint=False,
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
        shape = self.m + 1.0
        z = stable_beta_ppf_standardized(
            shape,
            shape,
            float(q),
        )
        return map_standardized_beta_quantile_to_support(
            shape,
            shape,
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
            physical_beta_density(
                self.m + 1, self.m + 1, x, -self.a, 2 * self.a, self.a, logarithmic=True
            )
        )

    def logpdf_vec(self, x):
        """Vectorized log probability density function."""
        return physical_beta_density(
            self.m + 1, self.m + 1, x, -self.a, 2 * self.a, self.a, logarithmic=True
        )

    def sf(self, x: float) -> float:
        """Evaluate the physical survival probability stably."""
        return physical_beta_probability(
            self.m + 1.0,
            self.m + 1.0,
            x,
            -self.a,
            2 * self.a,
            survival=True,
            small_shape_hint=False,
        )

    def sf_vec(self, x):
        """Vectorized survival function."""
        x_arr = np.asarray(x, dtype=float)
        return np.vectorize(lambda xi: self.sf(float(xi)), otypes=[float])(x_arr)

    def isf(self, q: float) -> float:
        """Invert the direct physical survival function."""
        return physical_beta_isf(
            self.m + 1.0,
            self.m + 1.0,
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
        shape = self.m + 1.0
        # H(X) = H(Z) + log(scale)
        return float(stats.beta.entropy(shape, shape) + np.log(2 * self.a))

    def rvs(self, size=None, random_state=None):
        """Random variates."""
        shape = self.m + 1.0
        z = stats.beta.rvs(shape, shape, size=size, random_state=random_state)
        return -self.a + 2 * self.a * z

    def logcdf(self, x):
        return physical_beta_probability(
            self.m + 1, self.m + 1, x, -self.a, 2 * self.a, survival=False, logarithmic=True
        )

    def logsf(self, x):
        return physical_beta_probability(
            self.m + 1, self.m + 1, x, -self.a, 2 * self.a, survival=True, logarithmic=True
        )

    def mean(self) -> float:
        """Mean of the distribution."""
        return 0.0

    def var(self) -> float:
        """Variance of the distribution."""
        return self.a * (self.a / (2 * self.m + 3))

    def skew(self) -> float:
        """Skewness of the distribution."""
        return 0.0  # Symmetric distribution

    def kurt(self) -> float:
        """Kurtosis of the distribution (Pearson's kurtosis)."""
        return 3.0 * (2 * self.m + 3) / (2 * self.m + 5)

    def _get_support(self) -> tuple[float, float]:
        """Get the support of the distribution."""
        return (-self.a, self.a)

    @classmethod
    def from_moments(
        cls, mean: float, var: float, skew: float, kurt: float
    ) -> "Type2SymmetricBetaSpec":
        """
        Create Type II spec from moments.

        Type II is symmetric (skew = 0) with finite support [-a, a].
        """
        if abs(skew) > 1e-6:
            raise ValueError("Type II requires zero skewness (symmetric)")
        if kurt >= 3:
            raise ValueError("Type II requires kurtosis < 3")
        # From variance: var = a^2 / (2*m + 3)
        # From kurtosis: kurt = 3(2*m + 3) / (2*m + 5)
        # Solve for m, then a

        # Solve kurtosis equation for m
        # kurt = 3(2*m + 3) / (2*m + 5)
        # kurt(2*m + 5) = 3(2*m + 3)
        # 2*kurt*m + 5*kurt = 6*m + 9
        # m(2*kurt - 6) = 9 - 5*kurt
        # m = (9 - 5*kurt) / (2*kurt - 6)

        m = 3.0 / (3.0 - kurt) - 2.5
        if m <= 0 or not np.isfinite(m):
            raise ValueError("Type II requires 1.8 < kurtosis < 3")

        # From variance: a = sqrt(var * (2*m + 3))
        a = np.sqrt(var) * np.sqrt(2 * m + 3)

        return cls(m=m, a=a)
