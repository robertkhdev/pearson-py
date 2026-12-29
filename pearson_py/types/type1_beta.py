"""
Type I Pearson distribution (Beta).
"""

import math
from typing import Any, ClassVar

import numpy as np
from scipy.stats import beta

from ..core._factory import PearsonType
from ..core._moments import check_moment_bounds
from ._base import BasePearsonSpec
from ._beta_numerics import (
    map_standardized_beta_quantile_to_support,
    physical_beta_density,
    physical_beta_isf,
    physical_beta_probability,
    stable_beta_cdf_standardized,
    stable_beta_ppf_standardized,
    warn_unstable_beta_evaluation,
)

__all__ = ["Type1BetaSpec"]


class Type1BetaSpec(BasePearsonSpec):
    """Specification for Pearson Type I (Beta) distribution."""

    kind: ClassVar[PearsonType] = PearsonType.I
    # Treat loc/scale as standard rv_continuous parameters (not shapes)
    scipy_shapes: ClassVar[tuple[str, ...]] = ("a", "b")
    # Type I has finite, closed support; include boundaries in CDF evaluation.
    closed_support: ClassVar[bool] = True
    parameters: ClassVar[tuple[dict[str, Any], ...]] = (
        {"name": "a", "constraint": "positive", "finite": True, "default": 2.0},
        {"name": "b", "constraint": "positive", "finite": True, "default": 2.0},
        {"name": "loc", "constraint": None, "finite": True, "default": 0.0},
        {"name": "scale", "constraint": "positive", "finite": True, "default": 1.0},
    )

    def __init__(self, *, a: float = 2.0, b: float = 2.0, loc: float = 0.0, scale: float = 1.0):
        """
        Initialize Beta distribution specification.

        Parameters
        ----------
        a : float, optional
            First shape parameter, default 2.0
        b : float, optional
            Second shape parameter, default 2.0
        loc : float, optional
            Location parameter (lower bound), default 0.0
        scale : float, optional
            Scale parameter (width), default 1.0
        """
        if a <= 0:
            raise ValueError("Shape parameter 'a' must be positive")
        if b <= 0:
            raise ValueError("Shape parameter 'b' must be positive")
        if scale <= 0:
            raise ValueError("Scale parameter must be positive")

        super().__init__(a=a, b=b, loc=loc, scale=scale)
        self.a = a
        self.b = b
        self.loc = loc
        self.scale = scale
        self._small_shape_hint = False
        self._unstable_eval_warned = False

    def pdf(self, x: float) -> float:
        """Probability density function."""
        return float(
            physical_beta_density(
                self.a, self.b, x, self.loc, self.scale, self.loc + self.scale, logarithmic=False
            )
        )

    def pdf_vec(self, x):
        """Vectorized probability density function."""
        return physical_beta_density(
            self.a, self.b, x, self.loc, self.scale, self.loc + self.scale, logarithmic=False
        )

    def _warn_unstable_evaluation(self, context: str, detail: str) -> None:
        warn_unstable_beta_evaluation(
            self,
            f"Type I {context}",
            f"a={self.a}, b={self.b}; {detail}",
        )

    def _cdf_stable_standardized(self, t: float) -> float:
        # Stable CDF on the standardized support t in [0, 1].
        return stable_beta_cdf_standardized(
            self.a,
            self.b,
            t,
            small_shape_hint=self._small_shape_hint,
        )

    def _ppf_stable_standardized(self, q: float) -> float:
        return stable_beta_ppf_standardized(
            self.a,
            self.b,
            q,
            small_shape_hint=self._small_shape_hint,
        )

    def cdf(self, x: float) -> float:
        """Evaluate the physical cumulative probability stably."""
        return physical_beta_probability(
            self.a,
            self.b,
            x,
            self.loc,
            self.scale,
            survival=False,
            small_shape_hint=self._small_shape_hint,
        )

    def cdf_vec(self, x):
        """Vectorized cumulative distribution function."""
        x_arr = np.asarray(x, dtype=float)
        cdf_vals = np.empty_like(x_arr, dtype=float)
        for index, x_val in np.ndenumerate(x_arr):
            cdf_vals[index] = self.cdf(float(x_val))
        return cdf_vals

    def _map_standardized_quantile_to_support(self, q: float, t: float) -> float:
        return map_standardized_beta_quantile_to_support(
            self.a,
            self.b,
            q,
            t,
            self.loc,
            self.scale,
            small_shape_hint=self._small_shape_hint,
            warn=lambda detail: self._warn_unstable_evaluation("PPF", detail),
        )

    def ppf(self, q: float) -> float:
        """Percent point function (inverse CDF)."""
        q = float(q)
        if not 0.0 <= q <= 1.0:  # also rejects NaN
            return float("nan")
        t = self._ppf_stable_standardized(q)
        return self._map_standardized_quantile_to_support(q, t)

    def ppf_vec(self, q):
        """Vectorized percent point function."""
        q_arr = np.asarray(q, dtype=float)
        x_arr = np.empty_like(q_arr, dtype=float)
        for index, q_val in np.ndenumerate(q_arr):
            x_arr[index] = self.ppf(float(q_val))
        return x_arr

    def logpdf(self, x: float) -> float:
        """Log probability density function."""
        return float(
            physical_beta_density(
                self.a, self.b, x, self.loc, self.scale, self.loc + self.scale, logarithmic=True
            )
        )

    def logpdf_vec(self, x):
        """Vectorized log probability density function."""
        return physical_beta_density(
            self.a, self.b, x, self.loc, self.scale, self.loc + self.scale, logarithmic=True
        )

    def sf(self, x: float) -> float:
        """Evaluate the physical survival probability stably."""
        return physical_beta_probability(
            self.a,
            self.b,
            x,
            self.loc,
            self.scale,
            survival=True,
            small_shape_hint=self._small_shape_hint,
        )

    def sf_vec(self, x):
        """Vectorized survival function."""
        x_arr = np.asarray(x, dtype=float)
        sf_vals = np.empty_like(x_arr, dtype=float)
        for index, x_val in np.ndenumerate(x_arr):
            sf_vals[index] = self.sf(float(x_val))
        return sf_vals

    def isf(self, q: float) -> float:
        """Invert the direct physical survival function."""
        return physical_beta_isf(
            self.a,
            self.b,
            q,
            self.loc,
            self.scale,
            small_shape_hint=self._small_shape_hint,
            warn=lambda detail: self._warn_unstable_evaluation("ISF", detail),
        )

    def isf_vec(self, q):
        """Vectorized inverse survival function."""
        q_arr = np.asarray(q, dtype=float)
        x_arr = np.empty_like(q_arr, dtype=float)
        for index, q_val in np.ndenumerate(q_arr):
            x_arr[index] = self.isf(float(q_val))
        return x_arr

    def logcdf(self, x):
        return physical_beta_probability(
            self.a, self.b, x, self.loc, self.scale, survival=False, logarithmic=True
        )

    def logsf(self, x):
        return physical_beta_probability(
            self.a, self.b, x, self.loc, self.scale, survival=True, logarithmic=True
        )

    def mean(self) -> float:
        """Mean of the distribution."""
        return self.loc + self.scale * (self.a / (self.a + self.b))

    def var(self) -> float:
        """Variance of the distribution."""
        num = self.a * self.b
        den = (self.a + self.b) ** 2 * (self.a + self.b + 1)
        # The width can exceed sqrt(float64_max) for a finite variance.
        return self.scale * ((num / den) * self.scale)

    def skew(self) -> float:
        """Skewness of the distribution."""
        num = 2 * (self.b - self.a) * np.sqrt(self.a + self.b + 1)
        den = (self.a + self.b + 2) * np.sqrt(self.a * self.b)
        return float(num / den)

    def kurt(self) -> float:
        """Kurtosis of the distribution (Pearson's kurtosis)."""
        # Excess kurtosis formula
        num = 6 * (
            (self.a - self.b) ** 2 * (self.a + self.b + 1) - self.a * self.b * (self.a + self.b + 2)
        )
        den = self.a * self.b * (self.a + self.b + 2) * (self.a + self.b + 3)
        return 3.0 + float(num / den)

    def entropy(self) -> float:
        """Differential entropy."""
        return float(beta.entropy(self.a, self.b, loc=self.loc, scale=self.scale))

    def rvs(self, size=None, random_state=None):
        """Random variates."""
        return beta.rvs(
            self.a, self.b, loc=self.loc, scale=self.scale, size=size, random_state=random_state
        )

    def _get_support(self) -> tuple[float, float]:
        """Get the support of the distribution."""
        return (self.loc, self.loc + self.scale)

    @classmethod
    def from_moments(
        cls,
        mean: float,
        var: float,
        skew: float,
        kurt: float,
        *,
        bounds: tuple[float, float] | None = None,
        adopt_bounds: bool = False,
    ) -> "Type1BetaSpec":
        """Recover beta shapes from standardized moments and then determine support."""
        if not var > 0:
            raise ValueError("Variance must be positive")
        skew2 = float(skew) * float(skew)
        gap = kurt - (1 + skew2)
        gamma_gap = 3 + 1.5 * skew2 - kurt
        if not (gap > 0 and gamma_gap > 0):
            raise ValueError("Moments are outside the finite-support beta region")

        # Eliminating a*b between the beta skewness and kurtosis formulas
        # gives a+b directly. Unlike the Pearson DE roots, this remains
        # defined when the density's differential equation has zero slope.
        total = 3 * gap / gamma_gap
        imbalance = abs(skew) * (total + 2) / (2 * math.sqrt(total + 1))
        root_ratio = (imbalance + math.hypot(imbalance, 2)) / 2
        smaller = 1 / (1 + root_ratio**2)
        larger = 1 - smaller
        left, right = (smaller, larger) if skew >= 0 else (larger, smaller)
        width = math.sqrt(var) * math.sqrt((total + 1) / (left * right))
        lower = mean - width * left
        if adopt_bounds and bounds is None:
            raise ValueError("adopt_bounds requires explicit bounds")
        if bounds is not None:
            check_moment_bounds(bounds, (lower, lower + width), var, cls.kind.name)
            if adopt_bounds:
                lower, upper = bounds
                width = upper - lower
        return cls(a=total * left, b=total * right, loc=lower, scale=width)
