"""
Type VII Pearson distribution (Student's t).
"""

import math
from typing import Any, ClassVar

import numpy as np
from scipy.stats import t

from ..core._factory import PearsonType
from ..exceptions import PrecisionError
from ._base import BasePearsonSpec
from ._log_tails import student_tail
from ._tail_quantiles import student_quantile


def student_logpdf(x, nu, loc, scale):
    """Keep the kernel in log space when the squared distance overflows."""
    x, nu, loc, scale = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (x, nu, loc, scale))
    )
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        distance = np.abs(x - loc)
        log_distance = np.where(
            np.isinf(distance), np.log(np.abs(x / 2 - loc / 2)) + math.log(2), np.log(distance)
        )
        log_ratio = 2 * (log_distance - np.log(scale)) - np.log(nu)
        # logaddexp(0, log_ratio) is log(1 + z**2 / nu).
        value = t.logpdf(0.0, nu) - np.log(scale) - ((nu + 1) / 2) * np.logaddexp(0.0, log_ratio)
        valid = (nu > 0) & (scale > 0) & np.isfinite(nu) & np.isfinite(scale) & np.isfinite(loc)
        return np.where(valid, value, np.nan)[()]


__all__ = ["Type7StudentTSpec"]


class Type7StudentTSpec(BasePearsonSpec):
    """Specification for Pearson Type VII (Student's t) distribution."""

    kind: ClassVar[PearsonType] = PearsonType.VII
    scipy_shapes: ClassVar[tuple[str, ...]] = ("nu",)
    parameters: ClassVar[tuple[dict[str, Any], ...]] = (
        {"name": "nu", "constraint": "positive", "finite": True, "default": 5.0},
        {"name": "loc", "constraint": None, "finite": True, "default": 0.0},
        {"name": "scale", "constraint": "positive", "finite": True, "default": 1.0},
    )

    def __init__(self, *, nu: float = 5.0, loc: float = 0.0, scale: float = 1.0):
        """
        Initialize Student's t distribution specification.

        Parameters
        ----------
        nu : float, optional
            Degrees of freedom, default 5.0
        loc : float, optional
            Location parameter, default 0.0
        scale : float, optional
            Scale parameter, default 1.0
        """
        if nu <= 0:
            raise ValueError("Degrees of freedom 'nu' must be positive")
        if scale <= 0:
            raise ValueError("Scale parameter must be positive")

        super().__init__(nu=nu, loc=loc, scale=scale)
        self.nu = nu
        self.loc = loc
        self.scale = scale

    def pdf(self, x):
        return float(self.pdf_vec(x))

    def pdf_vec(self, x):
        return np.exp(student_logpdf(x, self.nu, self.loc, self.scale))

    def cdf(self, x):
        return float(self.cdf_vec(x))

    def cdf_vec(self, x):
        return student_tail(x, self.nu, self.loc, self.scale, survival=False, logarithmic=False)

    def ppf(self, q):
        return float(self.ppf_vec(q))

    def ppf_vec(self, q):
        return student_quantile(q, self.nu, self.loc, self.scale, survival=False)

    def logpdf(self, x):
        return float(self.logpdf_vec(x))

    def logpdf_vec(self, x):
        return student_logpdf(x, self.nu, self.loc, self.scale)

    def sf(self, x):
        return float(self.sf_vec(x))

    def sf_vec(self, x):
        return student_tail(x, self.nu, self.loc, self.scale, survival=True, logarithmic=False)

    def isf(self, q):
        return float(self.isf_vec(q))

    def isf_vec(self, q):
        return student_quantile(q, self.nu, self.loc, self.scale, survival=True)

    def entropy(self) -> float:
        """Differential entropy."""
        return float(t.entropy(df=self.nu, loc=self.loc, scale=self.scale))

    def rvs(self, size=None, random_state=None):
        """Random variates."""
        return t.rvs(
            df=self.nu, loc=self.loc, scale=self.scale, size=size, random_state=random_state
        )

    def logcdf(self, x):
        return float(self.logcdf_vec(x))

    def logcdf_vec(self, x):
        return student_tail(x, self.nu, self.loc, self.scale, survival=False, logarithmic=True)

    def logsf(self, x):
        return float(self.logsf_vec(x))

    def logsf_vec(self, x):
        return student_tail(x, self.nu, self.loc, self.scale, survival=True, logarithmic=True)

    def mean(self) -> float:
        """Mean of the distribution."""
        if self.nu <= 1:
            return float("inf")  # SciPy sentinel for an undefined Student-t mean
        return self.loc

    def var(self) -> float:
        """Variance of the distribution."""
        if self.nu <= 2:
            return float("nan") if self.nu <= 1 else float("inf")
        return self.scale**2 * (self.nu / (self.nu - 2))

    def skew(self) -> float:
        """Skewness of the distribution."""
        if self.nu <= 3:
            return float("nan")
        return 0.0  # Student's t is symmetric

    def kurt(self) -> float:
        """Kurtosis of the distribution (Pearson's kurtosis)."""
        if self.nu <= 4:
            return float("nan") if self.nu <= 2 else float("inf")
        return 3.0 + 6.0 / (self.nu - 4)

    def moment(self, order: int) -> float:
        """Physical raw moment, finite for order < nu."""
        from ..core._raw_moments import raw_moment

        return raw_moment(self.kind.name, (self.nu,), self.loc, self.scale, order)

    def _get_support(self) -> tuple[float, float]:
        """Get the support of the distribution."""
        return (-np.inf, np.inf)

    @classmethod
    def from_moments(cls, mean: float, var: float, skew: float, kurt: float):
        """
        Create Type VII distribution from moments.

        Parameters
        ----------
        mean, var, skew, kurt : float
            The first four moments

        Returns
        -------
        Type7StudentTSpec
            Configured distribution instance
        """
        # For Student's t: kurt = 3 + 6/(nu-4), skew = 0
        # Solve: nu = 4 + 6/(kurt - 3)
        if kurt <= 3:
            raise ValueError("Kurtosis must be > 3 for Student's t distribution")

        nu = 4.0 + 6.0 / (float(kurt) - 3.0)
        # A rounded degree of freedom can cross the fourth-moment pole
        # or change the moment materially even while it stays above four.
        if nu <= 4 or not math.isclose(3 + 6 / (nu - 4), kurt, rel_tol=1e-12):
            raise PrecisionError("Type VII kurtosis cannot be recovered in float64")

        # Scale parameter from variance: var = scale^2 * nu / (nu - 2)
        scale = math.sqrt(var * ((nu - 2) / nu))

        return cls(nu=nu, loc=mean, scale=scale)
