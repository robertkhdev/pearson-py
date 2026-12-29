"""Public exception and warning categories for Pearson distributions."""

__all__ = [
    "BetaQuantilePrecisionWarning",
    "ConvergenceError",
    "MomentDomainError",
    "PearsonError",
    "PearsonPrecisionWarning",
    "PrecisionError",
    "UnsupportedTypeError",
]


class PearsonError(Exception):
    """Base exception class for pearson_py."""


class MomentDomainError(PearsonError, ValueError):
    """The supplied moments are outside the continuous Pearson domain."""


class ConvergenceError(PearsonError, RuntimeError):
    """A numerical solver or quadrature could not establish a reliable result."""


class PrecisionError(PearsonError, ValueError):
    """The numerical representation cannot resolve the requested distribution."""


class UnsupportedTypeError(PearsonError):
    """The requested Pearson type or estimator is unavailable."""


class PearsonPrecisionWarning(RuntimeWarning):
    """A result is limited by the resolution or range of floating point."""


class BetaQuantilePrecisionWarning(PearsonPrecisionWarning):
    """A bounded quantile cannot meet the requested probability tolerance."""
