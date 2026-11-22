"""
Base class for Pearson distribution specifications.
"""

import math
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
from scipy import integrate

from ..core._constraints import parse_constraint
from ..core._factory import PearsonType

__all__ = ["BasePearsonSpec"]


class BasePearsonSpec(ABC):
    """
    Base class for Pearson distribution specifications.

    This class defines the minimal interface that all Pearson type
    specifications must implement. The actual SciPy-compatible
    distributions are created by wrapping these specs with
    the frozen scipy.stats.rv_continuous protocol.
    """

    # Class attributes that subclasses must define
    kind: ClassVar[PearsonType]
    parameters: ClassVar[tuple[dict[str, Any], ...]]

    def __init__(self, **params):
        """Initialize the specification with given parameters."""
        self._validate_parameters(params)
        for name, value in params.items():
            setattr(self, name, value)

    def _validate_parameters(self, params: dict[str, Any]) -> None:
        """Validate parameters against the class ``parameters`` metadata."""
        type(self)._validate_param_values(params)

    @classmethod
    def _validate_param_values(cls, params: dict[str, Any]) -> None:
        """Check declared parameters for finiteness and constraint bounds.

        Parameters not described in the metadata are ignored; subclasses may
        enforce stricter ad-hoc conditions in ``__init__`` before delegating
        here.

        Raises
        ------
        ValueError
            If a declared parameter is non-finite (when the metadata marks it
            ``finite``) or violates its declared constraint.
        """
        for pdef in getattr(cls, "parameters", ()):
            if not isinstance(pdef, dict):
                continue
            name = pdef.get("name")
            if not isinstance(name, str) or name not in params:
                continue
            value = params[name]
            if pdef.get("finite") and not math.isfinite(value):
                raise ValueError(f"Parameter {name!r} must be finite, got {value!r}")
            constraint = pdef.get("constraint")
            if constraint is None:
                continue
            if not parse_constraint(constraint, name).contains(value):
                raise ValueError(
                    f"Parameter {name!r} violates constraint {constraint!r}, got {value!r}"
                )

    @classmethod
    def _check_param_values(cls, **params: Any) -> bool:
        """Boolean form of ``_validate_param_values`` for SciPy ``_argcheck``."""
        try:
            cls._validate_param_values(params)
        except (TypeError, ValueError):
            return False
        return True

    @abstractmethod
    def pdf(self, x: float) -> float:
        """Probability density function."""
        pass

    @abstractmethod
    def cdf(self, x: float) -> float:
        """Cumulative distribution function."""
        pass

    @abstractmethod
    def ppf(self, q: float) -> float:
        """Percent point function (inverse CDF)."""
        pass

    def _central_moment(self, order: int) -> float:
        """Central moment of ``order`` by numerical integration of the PDF."""
        mu = self.mean() if order > 1 else 0.0

        def integrand(x: float) -> float:
            return (x - mu) ** order * self.pdf(x)

        bounds = self._get_support()
        result, _ = integrate.quad(integrand, bounds[0], bounds[1])
        return result

    def mean(self) -> float:
        """Mean of the distribution.

        Numerical-integration fallback; subclasses should override with
        analytical formulas when available.
        """

        def integrand(x: float) -> float:
            return x * self.pdf(x)

        bounds = self._get_support()
        result, _ = integrate.quad(integrand, bounds[0], bounds[1])
        return result

    def var(self) -> float:
        """Variance of the distribution.

        Numerical-integration fallback; subclasses should override with
        analytical formulas when available.
        """
        return self._central_moment(2)

    def skew(self) -> float:
        """Skewness of the distribution.

        Numerical-integration fallback; subclasses should override with
        analytical formulas when available.
        """
        return self._central_moment(3) / self.var() ** 1.5

    def kurt(self) -> float:
        """Kurtosis of the distribution (Pearson's kurtosis, not excess).

        Numerical-integration fallback; subclasses should override with
        analytical formulas when available.
        """
        return self._central_moment(4) / self.var() ** 2

    def _get_support(self) -> tuple[float, float]:
        """Get the support of the distribution for integration."""
        # Default to (-inf, inf) - subclasses should override
        return (-np.inf, np.inf)
