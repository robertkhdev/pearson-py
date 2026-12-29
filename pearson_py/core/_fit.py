"""Sample moment estimation and diagnostics for continuous Pearson fits."""

import math
from dataclasses import dataclass
from typing import Generic, Literal, NamedTuple, TypeAlias, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..exceptions import MomentDomainError, PrecisionError
from ._classify import DEFAULT_TOLERANCE, classification_margins
from ._factory import FrozenPearson, PearsonType

Convention: TypeAlias = Literal["sample", "empirical"]
Method: TypeAlias = Literal["MM", "MLE", "LMOM"]


class FitMoments(NamedTuple):
    """Mean, variance, standardized skewness and Pearson kurtosis (normal = 3)."""

    mean: float
    variance: float
    skewness: float
    kurtosis: float


@dataclass(frozen=True)
class FitDiagnostics:
    """Moment targets and checks on the final law. No sample values are retained."""

    method: Literal["MM"]
    convention: Convention
    n: int
    kind: PearsonType
    sample_moments: FitMoments
    fitted_moments: FitMoments
    support: tuple[float, float]
    bounds: tuple[float, float] | None
    adopt_bounds: bool
    n_below: int
    n_above: int
    classification_tolerance: float = DEFAULT_TOLERANCE

    @property
    def variance_ddof(self) -> int:
        """The variance denominator is n minus this value."""
        return int(self.convention == "sample")

    @property
    def n_outside(self) -> int:
        """Observations strictly beyond either fitted endpoint."""
        return self.n_below + self.n_above

    @property
    def residuals(self) -> FitMoments:
        """Reconstructed values minus the original sample targets."""
        return FitMoments(
            *(a - b for a, b in zip(self.fitted_moments, self.sample_moments, strict=True))
        )

    @property
    def boundary_margins(self) -> dict[str, float]:
        """Signed differences from the reference values on the classifier's path."""
        return classification_margins(
            self.sample_moments.skewness,
            self.sample_moments.kurtosis,
            self.classification_tolerance,
        )


_Diagnostics = TypeVar("_Diagnostics", covariant=True)


class FitResult(NamedTuple, Generic[_Diagnostics]):
    """A frozen Pearson distribution and the diagnostics for its fit."""

    distribution: FrozenPearson
    diagnostics: _Diagnostics


def validate_sample(data: ArrayLike) -> NDArray[np.float64]:
    """Validate observations independently of the estimator's moment requirements."""
    if np.ma.is_masked(data):
        raise ValueError("fit requires observations without missing or masked values")
    values = np.asarray(data)
    if values.ndim != 1:
        raise ValueError(
            f"fit requires one-dimensional data, got an array with shape {values.shape}. "
            "Flatten it explicitly if all values are one sample."
        )
    if values.size < 2:
        raise ValueError(
            f"fit requires at least 2 observations to estimate moments, got {values.size}"
        )
    if values.dtype.kind not in "iuf":
        raise ValueError("fit requires real numeric observations")
    with np.errstate(over="ignore"):
        sample = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(sample)):
        raise ValueError("fit requires all observations to be finite (no NaN or inf)")
    if values.dtype.kind in "iu" and (np.any(values > 2**53) or np.any(values < -(2**53))):
        if any(int(x) != int(y) for x, y in zip(values, sample, strict=True)):
            raise PrecisionError("Integer observations cannot be represented exactly in float64")
    return sample


def fit_method_of_moments(
    data: NDArray[np.float64], convention: Convention = "sample"
) -> FitMoments:
    """Compute empirical shape ratios and the selected variance on validated data."""
    lower, upper = float(np.min(data)), float(np.max(data))
    if lower == upper:
        raise MomentDomainError("Variance must be positive for a continuous Pearson moment fit")
    if np.all((data == lower) | (data == upper)):
        raise MomentDomainError("A two-point sample has no continuous Pearson moment fit")

    # Center in local coordinates so rounding the physical mean cannot distort
    # the higher moments. A power-of-two scale keeps all powers representable
    # even when the raw fourth power would overflow or underflow.
    span = upper - lower
    if not math.isfinite(span):
        raise PrecisionError("Sample variance exceeds float64 range")
    exponent = math.frexp(span)[1]
    n = data.size
    # Project zero onto the data range. For a tightly clustered sample
    # this removes the common offset before summing. When signs differ
    # keep zero so that cancellation in the original mean is preserved.
    origin = min(max(0.0, lower), upper)
    with np.errstate(under="ignore"):
        scaled = np.ldexp(data - origin, -exponent)
        local_mean = math.fsum(scaled) / n
        z = scaled - local_mean
        square = z * z
        m2 = math.fsum(square) / n
        m3 = math.fsum(square * z) / n
        m4 = math.fsum(square * square) / n
    ddof = int(convention == "sample")
    try:
        variance = math.ldexp(m2 * (n / (n - ddof)), 2 * exponent)
    except OverflowError as exc:
        raise PrecisionError("Sample variance exceeds float64 range") from exc
    if variance == 0:
        raise PrecisionError("Sample variance underflows float64")
    skewness = m3 / (m2 * math.sqrt(m2))
    kurtosis = m4 / (m2 * m2)
    # A three-or-more-point law has a strictly positive Pearson gap.
    # Near equality, subtracting rounded ratios can invent a one-ulp gap.
    # For standardized t, E[(t**2 - skewness*t - 1)**2] is the same gap.
    boundary = 1 + skewness * skewness
    if kurtosis - boundary <= math.sqrt(math.ulp(1.0)) * kurtosis:
        t = z / math.sqrt(m2)
        gap = math.fsum((t * (t - skewness) - 1) ** 2) / n
        if gap < math.ulp(boundary):
            raise PrecisionError("Cannot resolve the sample's distance from the two-point boundary")
        kurtosis = boundary + gap
    mean = origin + math.ldexp(local_mean, exponent)
    return FitMoments(mean, variance, skewness, kurtosis)


def diagnose_fit(
    law: FrozenPearson,
    data: NDArray[np.float64],
    targets: FitMoments,
    convention: Convention,
    bounds: tuple[float, float] | None,
    adopt_bounds: bool,
) -> FitResult[FitDiagnostics]:
    """Recompute moments and count exclusions on the returned physical support."""
    mean, variance, skew, excess = law.stats("mvsk")
    reconstructed = FitMoments(float(mean), float(variance), float(skew), float(excess) + 3)
    if not all(map(math.isfinite, reconstructed)) or reconstructed.variance <= 0:
        raise PrecisionError("The fitted moments cannot be resolved in float64")
    lo, hi = law.support()
    lower, upper = float(lo), float(hi)
    return FitResult(
        law,
        FitDiagnostics(
            method="MM",
            convention=convention,
            n=data.size,
            kind=law.kind,
            sample_moments=targets,
            fitted_moments=reconstructed,
            support=(lower, upper),
            bounds=bounds,
            adopt_bounds=adopt_bounds,
            n_below=int(np.count_nonzero(data < lower)),
            n_above=int(np.count_nonzero(data > upper)),
        ),
    )
