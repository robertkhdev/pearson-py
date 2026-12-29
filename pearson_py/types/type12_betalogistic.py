"""
Pearson Type XII distribution (Beta-logistic).
"""

from typing import Any, ClassVar

import numpy as np
from scipy import stats

from ..core._factory import PearsonType
from ..core._moments import pearson_coefficients_from_variance
from ._base import BasePearsonSpec
from ._beta_numerics import (
    map_standardized_beta_quantile_to_support,
    physical_beta_density,
    physical_beta_isf,
    physical_beta_probability,
    stable_beta_ppf_standardized,
    warn_unstable_beta_evaluation,
)

__all__ = ["Type12Spec"]


class Type12Spec(BasePearsonSpec):
    """
    Pearson Type XII distribution specification.

    This is a Beta-logistic distribution with finite support.

    Parameters
    ----------
    m : float
        First shape parameter (m > 0)
    n : float
        Second shape parameter (n > 0)
    lambda_ : float
        Location parameter (center of distribution)
    sigma : float
        Scale parameter (sigma > 0), support is (λ-σ, λ+σ)
    """

    kind: ClassVar[PearsonType] = PearsonType.XII
    scipy_shapes: ClassVar[tuple[str, ...]] = ("m", "n")
    scipy_loc_param: ClassVar[str] = "lambda_"
    scipy_scale_param: ClassVar[str] = "sigma"
    parameters: ClassVar[tuple[dict[str, Any], ...]] = (
        {"name": "m", "constraint": "positive", "finite": True, "default": 2.0},
        {"name": "n", "constraint": "positive", "finite": True, "default": 2.0},
        {"name": "lambda_", "constraint": None, "finite": True, "default": 0.0},
        {"name": "sigma", "constraint": "positive", "finite": True, "default": 1.0},
    )

    def __init__(self, *, m: float = 2.0, n: float = 2.0, lambda_: float = 0.0, sigma: float = 1.0):
        """
        Initialize Type XII distribution specification.

        Parameters
        ----------
        m : float, optional
            First shape parameter, default 2.0
        n : float, optional
            Second shape parameter, default 2.0
        lambda_ : float, optional
            Location parameter, default 0.0
        sigma : float, optional
            Scale parameter, default 1.0
        """
        if m <= 0:
            raise ValueError("Shape parameter 'm' must be positive")
        if n <= 0:
            raise ValueError("Shape parameter 'n' must be positive")
        if sigma <= 0:
            raise ValueError("Scale parameter 'sigma' must be positive")

        super().__init__(m=m, n=n, lambda_=lambda_, sigma=sigma)
        self.m = m
        self.n = n
        self.lambda_ = lambda_
        self.sigma = sigma
        self._unstable_eval_warned = False

    def _beta_loc_scale(self) -> tuple[float, float]:
        return self.lambda_ - self.sigma, 2 * self.sigma

    def _warn_unstable_evaluation(self, context: str, detail: str) -> None:
        warn_unstable_beta_evaluation(
            self,
            f"Type XII {context}",
            f"m={self.m}, n={self.n}; lambda_={self.lambda_}; sigma={self.sigma}; {detail}",
        )

    def pdf(self, x: float) -> float:
        """Probability density function."""
        return float(
            physical_beta_density(
                self.m,
                self.n,
                x,
                self.lambda_ - self.sigma,
                2 * self.sigma,
                self.lambda_ + self.sigma,
                logarithmic=False,
            )
        )

    def pdf_vec(self, x: np.ndarray) -> np.ndarray:
        """Vectorized probability density function."""
        return physical_beta_density(
            self.m,
            self.n,
            x,
            self.lambda_ - self.sigma,
            2 * self.sigma,
            self.lambda_ + self.sigma,
            logarithmic=False,
        )

    def cdf(self, x: float) -> float:
        """Evaluate the physical cumulative probability stably."""
        return physical_beta_probability(
            self.m,
            self.n,
            x,
            self.lambda_ - self.sigma,
            2 * self.sigma,
            survival=False,
            small_shape_hint=False,
        )

    def cdf_vec(self, x: np.ndarray) -> np.ndarray:
        """Vectorized cumulative distribution function."""
        x_arr = np.asarray(x, dtype=float)
        return np.vectorize(lambda xi: self.cdf(float(xi)), otypes=[float])(x_arr)

    def ppf(self, q: float) -> float:
        """Percent point function (inverse CDF)."""
        q = float(q)
        if not 0.0 <= q <= 1.0:  # also rejects NaN
            return float("nan")
        loc, scale = self._beta_loc_scale()
        z = stable_beta_ppf_standardized(
            self.m,
            self.n,
            q,
        )
        return map_standardized_beta_quantile_to_support(
            self.m,
            self.n,
            q,
            z,
            loc,
            scale,
            warn=lambda detail: self._warn_unstable_evaluation("PPF", detail),
        )

    def ppf_vec(self, q: np.ndarray) -> np.ndarray:
        """Vectorized percent point function."""
        q_arr = np.asarray(q, dtype=float)
        return np.vectorize(lambda qi: self.ppf(float(qi)), otypes=[float])(q_arr)

    def sf(self, x: float) -> float:
        """Evaluate the physical survival probability stably."""
        return physical_beta_probability(
            self.m,
            self.n,
            x,
            self.lambda_ - self.sigma,
            2 * self.sigma,
            survival=True,
            small_shape_hint=False,
        )

    def sf_vec(self, x: np.ndarray) -> np.ndarray:
        """Vectorized survival function."""
        x_arr = np.asarray(x, dtype=float)
        return np.vectorize(lambda xi: self.sf(float(xi)), otypes=[float])(x_arr)

    def isf(self, q: float) -> float:
        """Invert the direct physical survival function."""
        return physical_beta_isf(
            self.m,
            self.n,
            q,
            self.lambda_ - self.sigma,
            2 * self.sigma,
            small_shape_hint=False,
            warn=lambda detail: self._warn_unstable_evaluation("ISF", detail),
        )

    def isf_vec(self, q: np.ndarray) -> np.ndarray:
        """Vectorized inverse survival function."""
        q_arr = np.asarray(q, dtype=float)
        return np.vectorize(lambda qi: self.isf(float(qi)), otypes=[float])(q_arr)

    def logpdf(self, x):
        """Evaluate logpdf directly in log space."""
        return float(
            physical_beta_density(
                self.m,
                self.n,
                x,
                self.lambda_ - self.sigma,
                2 * self.sigma,
                self.lambda_ + self.sigma,
                logarithmic=True,
            )
        )

    def logcdf(self, x):
        return physical_beta_probability(
            self.m,
            self.n,
            x,
            self.lambda_ - self.sigma,
            2 * self.sigma,
            upper=self.lambda_ + self.sigma,
            survival=False,
            logarithmic=True,
        )

    def logsf(self, x):
        return physical_beta_probability(
            self.m,
            self.n,
            x,
            self.lambda_ - self.sigma,
            2 * self.sigma,
            upper=self.lambda_ + self.sigma,
            survival=True,
            logarithmic=True,
        )

    def entropy(self) -> float:
        return float(stats.beta.entropy(self.m, self.n) + np.log(2.0) + np.log(self.sigma))

    def mean(self) -> float:
        """Mean of the distribution."""
        # Mean of Beta(m, n) is m/(m+n)
        # Scaled/Shifted: loc + scale * m/(m+n)
        # loc = lambda - sigma, scale = 2*sigma
        beta_mean = self.m / (self.m + self.n)
        return (self.lambda_ - self.sigma) + (2 * self.sigma) * beta_mean

    def var(self) -> float:
        """Variance of the distribution."""
        # Variance of Beta(m, n) is mn / ((m+n)^2(m+n+1))
        # Scaled: scale^2 * ...
        beta_var = (self.m * self.n) / ((self.m + self.n) ** 2 * (self.m + self.n + 1))
        return (2 * self.sigma) ** 2 * beta_var

    def skew(self) -> float:
        """Skewness of the distribution."""
        # Skewness of Beta(m, n)
        num = 2 * (self.n - self.m) * np.sqrt(self.m + self.n + 1)
        den = (self.m + self.n + 2) * np.sqrt(self.m * self.n)
        return num / den

    def kurt(self) -> float:
        """Kurtosis of the distribution (Pearson's kurtosis)."""
        # Excess kurtosis of Beta(m, n)
        # 6[(m-n)^2(m+n+1) - mn(m+n+2)] / [mn(m+n+2)(m+n+3)]
        num = 6 * (
            (self.m - self.n) ** 2 * (self.m + self.n + 1) - self.m * self.n * (self.m + self.n + 2)
        )
        den = self.m * self.n * (self.m + self.n + 2) * (self.m + self.n + 3)
        return num / den + 3.0

    def _get_support(self) -> tuple[float, float]:
        """Get the support of the distribution."""
        return (self.lambda_ - self.sigma, self.lambda_ + self.sigma)

    @classmethod
    def from_moments(cls, mean: float, var: float, skew: float, kurt: float) -> "Type12Spec":
        """
        Create Type XII spec from moments using exact Pearson system coefficients.
        """
        # 1. Get Pearson DE coefficients
        # Center before solving to avoid cancellation at large absolute means.
        params = pearson_coefficients_from_variance(0.0, var, skew, kurt)

        b0 = params["b0"]
        b1 = params["b1"]
        b2 = params["b2"]
        a0 = params["a0"]
        a1 = params["a1"]  # Should be -1.0

        # 2. Find roots of b2*x^2 + b1*x + b0 = 0
        # These roots define the support boundaries
        delta = b1**2 - 4 * b2 * b0
        if delta < 0:
            raise ValueError(
                "Complex roots detected - this moments set corresponds to Type IV, not Type XII/I"
            )

        sqrt_delta = np.sqrt(delta)
        r1 = (-b1 - sqrt_delta) / (2 * b2)
        r2 = (-b1 + sqrt_delta) / (2 * b2)

        # Ensure r1 < r2
        if r1 > r2:
            r1, r2 = r2, r1

        # 3. Calculate exponents m1, m2
        # m1 = (a0 + a1*r1) / (b2*(r1 - r2))
        # m2 = (a0 + a1*r2) / (b2*(r2 - r1))

        denom = b2 * (r1 - r2)
        m1 = (a0 + a1 * r1) / denom
        m2 = (a0 + a1 * r2) / (-denom)

        # 4. Convert to Type XII parameters
        # Beta parameters alpha = m1 + 1, beta = m2 + 1
        m = m1 + 1.0
        n = m2 + 1.0

        # Support is (lambda - sigma, lambda + sigma) = (r1, r2)
        # lambda = (r1 + r2) / 2
        # sigma = (r2 - r1) / 2
        lambda_ = mean + (r1 + r2) / 2.0
        sigma = (r2 - r1) / 2.0

        if m <= 0 or n <= 0:
            raise ValueError(
                f"Invalid shape parameters derived: m={m}, n={n}. Moments may be out of Type XII/I domain."
            )

        return cls(m=m, n=n, lambda_=lambda_, sigma=sigma)
