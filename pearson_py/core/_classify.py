"""
Core classification module for determining Pearson distribution types.
"""

import math
from numbers import Real

import numpy as np

from ..exceptions import MomentDomainError
from ._factory import PearsonType
from ._moments import _validate_moments

__all__ = ["classify_type"]

DEFAULT_TOLERANCE = 1e-8


def _validate_tolerance(tol: float) -> float:
    if isinstance(tol, bool) or not isinstance(tol, Real):
        raise ValueError("tol must be a positive finite real scalar")
    try:
        value = float(tol)
    except OverflowError as exc:
        raise ValueError("tol must be a positive finite real scalar") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError("tol must be a positive finite real scalar")
    return value


def _kappa_terms(beta1: float, beta2: float) -> tuple[float, float, float]:
    """Numerator and the two factors of the Pearson criterion denominator."""
    return (beta1 * (beta2 + 3) * (beta2 + 3), 4 * beta2 - 3 * beta1, 2 * beta2 - 3 * beta1 - 6)


def classification_margins(skew: float, kurt: float, tol: float) -> dict[str, float]:
    """Report signed classifier expressions for an already classified sample."""
    beta1 = skew * skew
    gaps = {"domain": kurt - (1 + beta1), "symmetry": skew}
    if abs(skew) < tol:
        gaps.update(normal=kurt - 3, uniform=kurt - 1.8)
    else:
        numerator, first, gamma = _kappa_terms(beta1, kurt)
        gaps["gamma"] = gamma
        if abs(gamma) < tol:
            gaps.update(exponential_skew_squared=beta1 - 4, exponential_kurtosis=kurt - 9)
        else:
            gaps["inverse_gamma"] = numerator / (4 * first * gamma) - 1
    return gaps


def classify_type(
    mean: float, var: float, skew: float, kurt: float, *, tol: float = DEFAULT_TOLERANCE
) -> PearsonType:
    """
    Classify the Pearson distribution type from moments.

    Parameters
    ----------
    mean : float
        Mean of the distribution
    var : float
        Variance of the distribution
    skew : float
        Skewness of the distribution
    kurt : float
        Kurtosis of the distribution (Pearson's kurtosis, not excess)
    tol : float, optional
        Positive finite comparison tolerance (default 1e-8)

    Returns
    -------
    PearsonType
        The classified Pearson distribution type

    Raises
    ------
    ValueError
        If tol is not a finite positive real scalar.
    MomentDomainError
        If any moment is non-finite, if ``var <= 0``, or if the moments are
        outside the valid Pearson domain (``kurt <= skew**2 + 1``)
    """
    eps = _validate_tolerance(tol)
    _validate_moments(mean, var, skew, kurt)

    # Multiplication (not **) so extreme-but-finite inputs overflow to inf
    # uniformly for both Python and NumPy floats instead of raising
    # OverflowError from float.__pow__; downstream checks then classify or
    # reject the moments deterministically.
    with np.errstate(over="ignore", invalid="ignore"):
        beta1 = float(skew) * float(skew)  # Squared skewness
    beta2 = kurt  # Pearson's kurtosis (not excess kurtosis)

    # Validity Check
    if beta2 <= 0:
        raise MomentDomainError("Kurtosis must be positive")
    if beta2 <= 1.0 + beta1:
        raise MomentDomainError("Invalid moments: kurtosis <= skewness^2 + 1")

    # Case 1: beta1 is close to 0 (Symmetric Distributions)
    if abs(skew) < eps:
        if abs(beta2 - 3) < eps:  # Normal distribution
            return PearsonType.NORMAL
        elif beta2 < 3:  # Kurtosis < 3
            if beta2 <= 1.8 + eps:  # U-shaped through uniform boundary
                return PearsonType.VIII
            else:  # 1.8 < kurtosis < 3
                return PearsonType.II
        else:  # beta2 > 3 + eps (heavy tails)
            return PearsonType.VII

    # If beta1 > 0 (asymmetric distributions), calculate kappa
    with np.errstate(over="ignore", invalid="ignore"):
        kappa_numerator, term_in_denom_1, term_in_denom_2 = _kappa_terms(beta1, beta2)

    # Case 2: Denominator of kappa is zero (kappa is infinite)
    if abs(term_in_denom_2) < eps:  # Line for Type III
        if abs(beta1 - 4) < eps and abs(beta2 - 9) < eps:
            return PearsonType.X  # Exponential
        else:
            return PearsonType.III  # Gamma

    if abs(term_in_denom_1) < eps:  # Line 4*beta2 - 3*beta1 = 0
        if term_in_denom_2 > 0:
            return PearsonType.VI
        else:
            return PearsonType.I

    # Case 3: Denominator of kappa is non-zero
    # Note: The standard formula for kappa includes a factor of 4 in the denominator.
    # kappa = beta1 * (beta2 + 3)^2 / [4 * (4*beta2 - 3*beta1) * (2*beta2 - 3*beta1 - 6)]
    with np.errstate(over="ignore", invalid="ignore"):
        kappa_denominator = 4 * term_in_denom_1 * term_in_denom_2

    if abs(kappa_denominator) < eps * eps:  # Numerically very large kappa
        if kappa_numerator > 0:
            if kappa_denominator > 0:
                return PearsonType.VI
            elif kappa_denominator < 0:
                return PearsonType.I

    with np.errstate(over="ignore", invalid="ignore"):
        kappa = kappa_numerator / kappa_denominator

    # Classify based on the finite kappa value
    if kappa < -eps:
        return PearsonType.I
    elif abs(kappa - 1) <= eps:
        return PearsonType.V
    elif kappa > 1:
        return PearsonType.VI
    elif 0 < kappa < 1:  # 0 < kappa < 1
        return PearsonType.IV
    elif abs(kappa) <= eps:  # kappa is numerically zero
        if kappa_denominator > 0:
            return PearsonType.IV  # Boundary of Type IV
        else:
            return PearsonType.I  # Boundary of Type I
    else:
        # With finite validated inputs this is reachable only when the kappa
        # intermediates overflow to inf/inf = nan (moments near 1e154).
        raise MomentDomainError(
            "Moments produce an indeterminate Pearson kappa "
            f"(kappa={kappa!r} from beta1={beta1!r}, beta2={beta2!r}); "
            "the moments are too extreme to classify"
        )
