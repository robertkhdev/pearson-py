"""
Type III Pearson distribution (Gamma family).
"""

import math
from fractions import Fraction
from typing import Any, ClassVar

import numpy as np
from scipy.special import gammaln
from scipy.stats import gamma

from ..core._factory import PearsonType
from ._base import BasePearsonSpec
from ._density import log_ratio_minus_delta, stirling_residual
from ._log_tails import one_sided_log_tail

__all__ = ["Type3GammaSpec"]


def _large_gamma_logpdf(x, k, loc, theta):
    """Stirling form at large shape, retaining small displacements from the mean."""
    # Compute the center before subtracting it from x. In particular the
    # floating-point product k*theta can have already lost the displacement.
    mean_offset = Fraction(k) * Fraction(theta)
    center = Fraction(loc) + mean_offset
    x = np.asarray(x, dtype=float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if abs(center) > np.finfo(float).max or not math.isfinite(k * theta):
            # The center can be beyond the float range for finite parameters.
            # Scale the whole displacement before rounding to float64.
            r = np.vectorize(
                lambda v: float((Fraction(v) - center) / mean_offset) if math.isfinite(v) else v,
                otypes=[float],
            )(x)
        else:
            rounded = float(center)
            # A rounding unit of the mean may span a significant fraction
            # of the standard deviation. Retain the residual separately.
            residual = float(center - Fraction(rounded))
            r = ((x - rounded) - residual) / (k * theta)
        log_ratio = np.where(r < -0.5, np.log(x - loc) - math.log(theta) - math.log(k), np.log1p(r))
        deviance = log_ratio_minus_delta(r, log_ratio)
        correction = stirling_residual(k)
        log_density = (
            k * deviance
            - log_ratio
            - 0.5 * (math.log(2 * math.pi) + math.log(k))
            - math.log(theta)
            - correction
        )
        return np.where((x <= loc) | np.isposinf(x), -np.inf, log_density)


def gamma_density(x, k, loc, theta, *, logarithmic=False):
    """Physical density for both explicit and moment-based constructors."""
    if np.ndim(k) == np.ndim(loc) == np.ndim(theta) == 0:
        if k >= 1024 and theta > 0 and np.isfinite([k, loc, theta]).all():
            value = _large_gamma_logpdf(x, float(k), float(loc), float(theta))
            with np.errstate(over="ignore"):
                return (value if logarithmic else np.exp(value))[()]
    elif np.any(np.asarray(k) >= 1024):
        return np.vectorize(
            lambda v, a, shift, w: gamma_density(v, a, shift, w, logarithmic=logarithmic),
            otypes=[float],
        )(x, k, loc, theta)
    # A negative displacement can divide to -0, where a singular density
    # would be evaluated as though x were exactly on the support.
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        # Include the physical Jacobian before rounding a tiny unit density.
        log_result = gamma.logpdf(x, k, loc=loc, scale=theta)
        result = log_result if logarithmic else np.exp(log_result)
        gap = np.asarray(x, dtype=float) - loc
        tiny = (
            (gap != 0)
            & (np.abs(gap / theta) < np.finfo(float).tiny)
            & (np.asarray(k) > 0)
            & (np.asarray(theta) > 0)
        )
        if not np.any(tiny):
            return result
        log_density = (
            (np.asarray(k) - 1) * (np.log(gap) - np.log(theta)) - gammaln(k) - np.log(theta)
        )
        limit = np.where(gap < 0, -np.inf, log_density)
        return np.where(tiny, limit if logarithmic else np.exp(limit), result)[()]


def gamma_probability(x, k, loc, theta, *, survival=False):
    """Preserve small physical gaps even if division by the scale loses them."""
    method = gamma.sf if survival else gamma.cdf
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        result = method(x, k, loc=loc, scale=theta)
        gap = np.asarray(x, dtype=float) - loc
        retry = (
            (gap > 0)
            & np.isfinite(x)
            & (np.asarray(theta) > 0)
            & ((gap / theta < np.finfo(float).tiny) | (result < np.finfo(float).tiny))
        )
        if not np.any(retry):
            return result
        points, shapes, locations, scales = np.broadcast_arrays(x, k, loc, theta)
        log_mass = one_sided_log_tail(
            points[retry], (shapes[retry],), locations[retry], scales[retry], survival=survival
        )
        repaired = np.array(result, copy=True)
        repaired[retry] = np.exp(log_mass)
        return repaired[()]


class Type3GammaSpec(BasePearsonSpec):
    """Specification for Pearson Type III (Gamma) distribution."""

    kind: ClassVar[PearsonType] = PearsonType.III
    scipy_shapes: ClassVar[tuple[str, ...]] = ("k",)
    scipy_scale_param: ClassVar[str] = "theta"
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
        return float(gamma_density(x, self.k, self.loc, self.theta))

    def pdf_vec(self, x):
        """Vectorized probability density function."""
        return gamma_density(x, self.k, self.loc, self.theta)

    def cdf(self, x: float) -> float:
        """Cumulative distribution function."""
        return float(self.cdf_vec(x))

    def cdf_vec(self, x):
        """Vectorized cumulative distribution function."""
        return gamma_probability(x, self.k, self.loc, self.theta)

    def ppf(self, q: float) -> float:
        """Percent point function (inverse CDF)."""
        return float(gamma.ppf(q, a=self.k, loc=self.loc, scale=self.theta))

    def ppf_vec(self, q):
        """Vectorized percent point function."""
        return gamma.ppf(q, a=self.k, loc=self.loc, scale=self.theta)

    def logpdf(self, x: float) -> float:
        """Log probability density function."""
        return float(gamma_density(x, self.k, self.loc, self.theta, logarithmic=True))

    def logpdf_vec(self, x):
        """Vectorized log probability density function."""
        return gamma_density(x, self.k, self.loc, self.theta, logarithmic=True)

    def sf(self, x: float) -> float:
        """Survival function."""
        return float(self.sf_vec(x))

    def sf_vec(self, x):
        """Vectorized survival function."""
        return gamma_probability(x, self.k, self.loc, self.theta, survival=True)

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
        return float(self.logcdf_vec(x))

    def logcdf_vec(self, x):
        return one_sided_log_tail(x, (self.k,), self.loc, self.theta, survival=False)

    def logsf(self, x):
        """Evaluate logsf directly in log space."""
        return float(self.logsf_vec(x))

    def logsf_vec(self, x):
        return one_sided_log_tail(x, (self.k,), self.loc, self.theta, survival=True)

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
