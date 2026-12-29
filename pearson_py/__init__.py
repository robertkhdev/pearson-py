"""
pearson_py: A complete implementation of Pearson distribution system (Types 0-XII).

Provides SciPy-compatible continuous distributions for all Pearson types,
with support for moment-based construction and data fitting.
"""

from ._version import __version__
from .api import classify_type, fit, fit_with_diagnostics, from_moments, get_dist
from .core._endpoint import EndpointQuantile
from .core._estimators import FamilyFitDiagnostics
from .core._factory import BoundedPearson, FrozenPearson, PearsonType
from .core._fit import FitDiagnostics, FitMoments, FitResult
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
from .exceptions import (
    BetaQuantilePrecisionWarning,
    ConvergenceError,
    MomentDomainError,
    PearsonError,
    PearsonPrecisionWarning,
    PrecisionError,
    UnsupportedTypeError,
)

__all__ = [
    "BetaQuantilePrecisionWarning",
    "BoundedPearson",
    "ConvergenceError",
    "EndpointQuantile",
    "FamilyFitDiagnostics",
    "FitDiagnostics",
    "FitMoments",
    "FitResult",
    "FrozenPearson",
    "MomentDomainError",
    "Normal",
    "PearsonError",
    "PearsonPrecisionWarning",
    "PearsonType",
    "PrecisionError",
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
    "fit_with_diagnostics",
    "from_moments",
    "get_dist",
]
