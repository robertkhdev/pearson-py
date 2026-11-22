"""
pearson_py: A complete implementation of Pearson distribution system (Types 0-XII).

Provides SciPy-compatible continuous distributions for all Pearson types,
with support for moment-based construction and data fitting.
"""

from ._version import __version__
from .api import classify_type, fit, from_moments, get_dist
from .core._factory import PearsonType
from .exceptions import ConvergenceError, MomentDomainError, PearsonError, UnsupportedTypeError

# Import all distribution types when available
try:
    from .distributions import (
        Normal,
        TypeI,
        TypeII,
        TypeIII,
        TypeIV,
        TypeIX,
        TypeV,
        TypeVI,
        TypeVII,
        TypeVIII,
        TypeX,
        TypeXI,
        TypeXII,
    )
except ImportError:
    # Graceful fallback during development
    pass

__all__ = [
    "ConvergenceError",
    "MomentDomainError",
    "Normal",
    "PearsonError",
    "PearsonType",
    "TypeI",
    "TypeII",
    "TypeIII",
    "TypeIV",
    "TypeIX",
    "TypeV",
    "TypeVI",
    "TypeVII",
    "TypeVIII",
    "TypeX",
    "TypeXI",
    "TypeXII",
    "UnsupportedTypeError",
    "__version__",
    "classify_type",
    "fit",
    "from_moments",
    "get_dist",
]
