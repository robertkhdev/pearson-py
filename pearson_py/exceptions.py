"""
Exception classes for pearson_py package.
"""

__all__ = ["ConvergenceError", "MomentDomainError", "PearsonError", "UnsupportedTypeError"]


class PearsonError(Exception):
    """Base exception class for pearson_py package."""

    pass


class MomentDomainError(PearsonError, ValueError):
    """Raised when moments are outside the valid Pearson domain.

    Also a ``ValueError``, so callers may catch either.
    """

    pass


class ConvergenceError(PearsonError):
    """Raised when numerical solvers fail to converge."""

    pass


class UnsupportedTypeError(PearsonError):
    """Raised when a Pearson type is unsupported or ambiguous."""

    pass
