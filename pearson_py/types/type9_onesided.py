"""
Pearson Type IX distribution (one-sided power).
"""

from typing import Any, ClassVar

import numpy as np
from scipy import stats
from scipy.stats import beta as _log_reference

from ..core._factory import PearsonType
from ._base import BasePearsonSpec
from ._beta_numerics import (
    map_standardized_beta_quantile_to_support,
    physical_beta_isf,
    physical_beta_probability,
    stable_beta_ppf_standardized,
    warn_unstable_beta_evaluation,
)

__all__ = ["Type9Spec"]


class Type9Spec(BasePearsonSpec):
    """
    Pearson Type IX distribution specification.

    This is a one-sided power distribution with support on (-a, 0] or shifted.

    Parameters
    ----------
    m : float
        Shape parameter (0 < m < 1)
    a : float
        Scale parameter (a > 0)
    loc : float
        Location parameter (shifts the distribution)
    """

    kind: ClassVar[PearsonType] = PearsonType.IX
    scipy_shapes: ClassVar[tuple[str, ...]] = ("m",)
    # Width 'a' maps to the SciPy scale parameter rather than a shape.
    scipy_scale_param: ClassVar[str] = "a"
    parameters: ClassVar[tuple[dict[str, Any], ...]] = (
        {"name": "m", "constraint": "0 < m < 1", "finite": True, "default": 0.5},
        {"name": "a", "constraint": "positive", "finite": True, "default": 1.0},
        {"name": "loc", "constraint": None, "finite": True, "default": 0.0},
    )

    def __init__(self, *, m: float = 0.5, a: float = 1.0, loc: float = 0.0):
        """
        Initialize Type IX distribution specification.

        Parameters
        ----------
        m : float, optional
            Shape parameter (0 < m < 1), default 0.5
        a : float, optional
            Scale parameter, default 1.0
        loc : float, optional
            Location parameter, default 0.0
        """
        if not (0 < m < 1):
            raise ValueError("Shape parameter 'm' must be between 0 and 1")
        if a <= 0:
            raise ValueError("Scale parameter 'a' must be positive")

        super().__init__(m=m, a=a, loc=loc)
        self.m = m
        self.a = a
        self.loc = loc
        self._unstable_eval_warned = False

    def _beta_loc_scale(self) -> tuple[float, float]:
        return self.loc - self.a, self.a

    def _warn_unstable_evaluation(self, context: str, detail: str) -> None:
        warn_unstable_beta_evaluation(
            self,
            f"Type IX {context}",
            f"m={self.m}; a={self.a}; loc={self.loc}; {detail}",
        )

    def pdf(self, x: float) -> float:
        """Probability density function."""
        # Type IX is equivalent to Beta(1, m) scaled by 'a' and shifted by 'loc-a'
        # Or equivalently, X = loc - a*Y where Y ~ Beta(m, 1)
        # Support is (loc-a, loc]

        if x < self.loc - self.a or x > self.loc:
            return 0.0

        # Using the form derived from Beta(1, m):
        # f(x) = (m/a) * ((loc - x)/a)^(m-1)

        term = (self.loc - x) / self.a

        if term <= 0:  # Should be caught by bounds check, but for safety
            if self.m < 1:
                return float("inf")
            return 0.0

        try:
            return float((self.m / self.a) * term ** (self.m - 1))
        except ZeroDivisionError:
            if self.m < 1:
                return float("inf")
            raise

    def pdf_vec(self, x: np.ndarray) -> np.ndarray:
        """Vectorized probability density function."""
        # Use scipy.stats.beta(1, m, loc=loc-a, scale=a)
        return stats.beta.pdf(x, 1, self.m, loc=self.loc - self.a, scale=self.a)

    def cdf(self, x: float) -> float:
        """Evaluate the physical cumulative probability stably."""
        return physical_beta_probability(
            1.0,
            self.m,
            x,
            self.loc - self.a,
            self.a,
            survival=False,
            small_shape_hint=self.m < 0.25,
        )

    def cdf_vec(self, x):
        """Vectorized stable physical cumulative probability."""
        return np.vectorize(lambda value: self.cdf(float(value)), otypes=[float])(x)

    def ppf(self, q: float) -> float:
        """Percent point function (inverse CDF)."""
        q = float(q)
        if not 0.0 <= q <= 1.0:  # also rejects NaN
            return float("nan")
        loc, scale = self._beta_loc_scale()
        t = stable_beta_ppf_standardized(
            1.0,
            self.m,
            q,
            small_shape_hint=self.m < 0.25,
        )
        return map_standardized_beta_quantile_to_support(
            1.0,
            self.m,
            q,
            t,
            loc,
            scale,
            small_shape_hint=self.m < 0.25,
            warn=lambda detail: self._warn_unstable_evaluation("PPF", detail),
        )

    def ppf_vec(self, q: np.ndarray) -> np.ndarray:
        """Vectorized percent point function."""
        q_arr = np.asarray(q, dtype=float)
        return np.vectorize(lambda qi: self.ppf(float(qi)), otypes=[float])(q_arr)

    def sf(self, x: float) -> float:
        """Evaluate the physical survival probability stably."""
        return physical_beta_probability(
            1.0, self.m, x, self.loc - self.a, self.a, survival=True, small_shape_hint=self.m < 0.25
        )

    def sf_vec(self, x: np.ndarray) -> np.ndarray:
        """Vectorized survival function."""
        x_arr = np.asarray(x, dtype=float)
        return np.vectorize(lambda xi: self.sf(float(xi)), otypes=[float])(x_arr)

    def isf(self, q: float) -> float:
        """Invert the direct physical survival function."""
        return physical_beta_isf(
            1.0,
            self.m,
            q,
            self.loc - self.a,
            self.a,
            small_shape_hint=self.m < 0.25,
            warn=lambda detail: self._warn_unstable_evaluation("ISF", detail),
        )

    def isf_vec(self, q: np.ndarray) -> np.ndarray:
        """Vectorized inverse survival function."""
        q_arr = np.asarray(q, dtype=float)
        return np.vectorize(lambda qi: self.isf(float(qi)), otypes=[float])(q_arr)

    def logpdf(self, x):
        """Evaluate logpdf directly in log space."""
        return float(_log_reference.logpdf(x, 1, self.m, loc=self.loc - self.a, scale=self.a))

    def logcdf(self, x):
        return physical_beta_probability(
            1,
            self.m,
            x,
            self.loc - self.a,
            self.a,
            upper=self.loc,
            survival=False,
            logarithmic=True,
        )

    def logsf(self, x):
        return physical_beta_probability(
            1, self.m, x, self.loc - self.a, self.a, upper=self.loc, survival=True, logarithmic=True
        )

    def entropy(self) -> float:
        return float(stats.beta.entropy(1, self.m) + np.log(self.a))

    def mean(self) -> float:
        """Mean of the distribution."""
        # Mean of Beta(1, m) is 1/(1+m)
        # Scaled/Shifted: loc-a + a * 1/(1+m) = loc - a * m / (m+1)
        return self.loc - self.a * self.m / (self.m + 1)

    def var(self) -> float:
        """Variance of the distribution."""
        # Variance of Beta(1, m) is m / ((m+1)^2 * (m+2))
        # Scaled: a^2 * ...
        return self.a**2 * self.m / ((self.m + 1) ** 2 * (self.m + 2))

    def skew(self) -> float:
        """Skewness of the distribution."""
        # Skewness of Beta(1, m)
        # gamma1 = 2(m-1)sqrt(m+2) / ((m+3)sqrt(m))
        # Note: This is negative for m < 1
        num = 2 * (self.m - 1) * np.sqrt(self.m + 2)
        den = (self.m + 3) * np.sqrt(self.m)
        return num / den

    def kurt(self) -> float:
        """Kurtosis of the distribution (Pearson's kurtosis)."""
        # Excess kurtosis of Beta(1, m)
        # beta2 = 3(m+2)[2(m+1)^2 + m(m-5)] / [m(m+3)(m+4)]
        # excess = beta2 - 3
        m = self.m
        beta2 = 3 * (m + 2) * (2 * (m + 1) ** 2 + m * (m - 5)) / (m * (m + 3) * (m + 4))
        return beta2

    def _get_support(self) -> tuple[float, float]:
        """Get the support of the distribution."""
        return (self.loc - self.a, self.loc)

    @classmethod
    def from_moments(cls, mean: float, var: float, skew: float, kurt: float) -> "Type9Spec":
        """
        Create Type IX spec from moments.

        Type IX (Beta(1, m)) typically requires negative skewness for m < 1.
        """
        if skew >= 0:
            raise ValueError("Type IX (One-Sided) requires negative skewness.")

        # Solve for m using skewness
        # skew^2 = 4(m-1)^2(m+1) / ((m+3)^2 * m)
        # This leads to cubic equation:
        # (g^2 - 4)m^3 + (6g^2 + 4)m^2 + (9g^2 + 4)m - 4 = 0
        # where g = skew

        g2 = skew**2
        coeffs = [g2 - 4, 6 * g2 + 4, 9 * g2 + 4, -4]
        roots = np.roots(coeffs)

        # Filter for real roots in (0, 1)
        valid_m = []
        for r in roots:
            if np.isreal(r) and 0 < r.real < 1:
                valid_m.append(r.real)

        if not valid_m:
            raise ValueError(
                f"Could not find valid shape parameter m in (0, 1) for skewness {skew}"
            )

        m = valid_m[0]

        # Solve for a using variance
        # var = a^2 * m / ((m+1)^2 * (m+2))
        # a = sqrt(var * (m+1)^2 * (m+2) / m)
        a = np.sqrt(var * (m + 1) ** 2 * (m + 2) / m)

        # Solve for loc using mean
        # mean = loc - a * m / (m+1)
        # loc = mean + a * m / (m+1)
        loc = mean + a * m / (m + 1)

        return cls(m=m, a=a, loc=loc)
