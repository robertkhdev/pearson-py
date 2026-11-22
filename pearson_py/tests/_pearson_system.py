"""
Pearson system core calculations based on the differential equation approach.

Tests-only reference implementation kept as an independent cross-check of
the canonical classifier and converters; not part of the public package.

The Pearson system is defined by the differential equation:
(1/f(x)) * df/dx = (x - a) / (b0 + b1*x + b2*x^2)

This module provides functions to:
1. Convert moments to Pearson system parameters (b0, b1, b2)
2. Calculate support bounds from these parameters
3. Classify types based on the discriminant
"""

import math

import numpy as np

from pearson_py.core._factory import PearsonType
from pearson_py.exceptions import MomentDomainError


def moments_to_pearson_params(
    mean: float, var: float, skew: float, kurt: float
) -> dict[str, float]:
    """
    Convert moments to Pearson system parameters using the correct analytical formulas.

    The Pearson system is defined by: df/dx / f(x) = (x - a) / (b₀ + b₁x + b₂x²)

    This uses the theoretical relationships from Pearson theory to convert
    distribution moments to the Pearson ODE coefficients, based on the formulas
    from Johnson, Kotz, and Balakrishnan.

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

    Returns
    -------
    dict
        Dictionary with keys 'b0', 'b1', 'b2' for the denominator polynomial

    Raises
    ------
    MomentDomainError
        If moments are invalid for the Pearson system
    """
    # Validate moments
    if var <= 0:
        raise MomentDomainError("Variance must be positive")
    if kurt <= skew**2 + 1:
        raise MomentDomainError("Invalid moments: kurtosis must be > skewness^2 + 1")

    std_dev = math.sqrt(var)
    beta1 = skew**2  # Squared skewness (γ₁²)
    beta2 = kurt  # Pearson's kurtosis (β₂)

    # Calculate the denominator D for coefficients
    D_denominator = 10 * beta2 - 12 * beta1 - 18

    if abs(D_denominator) < 1e-12:
        raise MomentDomainError("Degenerate case in Pearson system (D = 0)")

    # Calculate coefficients c0, c1, c2 for the form p'(x)/p(x) = (a_jk - x) / (c0 + c1*x + c2*x^2)
    # from Johnson, Kotz, Balakrishnan.
    c0_jk = var * (4 * beta2 - 3 * beta1) / D_denominator
    c1_jk = skew * (beta2 + 3) * std_dev / D_denominator
    c2_jk = (2 * beta2 - 3 * beta1 - 6) / D_denominator

    # Our system is p'(x)/p(x) = (x - a) / (b0 + b1*x + b2*x^2).
    # This requires flipping the sign of the denominator from the JKB formulation.
    # So, b_i = -c_i_jk.

    b0 = -c0_jk
    b1 = -c1_jk
    b2 = -c2_jk

    return {"b0": b0, "b1": b1, "b2": b2}


def pearson_support_bounds(b0: float, b1: float, b2: float) -> tuple[float, float]:
    """
    Calculate support bounds from Pearson system parameters.

    Support bounds occur where the denominator equals zero: b0 + b1*x + b2*x^2 = 0

    Parameters
    ----------
    b0, b1, b2 : float
        Parameters of the Pearson system denominator polynomial

    Returns
    -------
    tuple
        (lower_bound, upper_bound) where bounds can be finite or ±inf
    """
    tol = 1e-12

    # Case 1: b2 ≠ 0 (quadratic denominator)
    if abs(b2) > tol:
        discriminant = b1**2 - 4 * b0 * b2

        if discriminant < -tol:
            # No real roots - infinite support (Type IV)
            return (-np.inf, np.inf)
        elif abs(discriminant) <= tol:
            # One repeated root (Type V)
            root = -b1 / (2 * b2)
            # The distribution is semi-infinite from the root.
            # Assuming the common case where support is (root, inf) for negative b1 (positive skew).
            if b1 < 0:
                return (root, np.inf)
            else:
                return (-np.inf, root)
        else:
            # Two distinct real roots
            sqrt_disc = math.sqrt(discriminant)
            root1 = (-b1 - sqrt_disc) / (2 * b2)
            root2 = (-b1 + sqrt_disc) / (2 * b2)

            lower_root = min(root1, root2)
            upper_root = max(root1, root2)

            if b2 > 0:
                # With this module's sign convention, positive b2 gives finite Type I support.
                return (lower_root, upper_root)
            else:
                # Negative b2 gives Type VI support outside one root.
                if b1 < 0:
                    return (upper_root, np.inf)
                else:
                    return (-np.inf, lower_root)

    # Case 2: b2 = 0, b1 ≠ 0 (linear denominator, Type III)
    elif abs(b1) > tol:
        root = -b0 / b1
        # For Type III (Gamma), support is semi-infinite.
        # The direction depends on the sign of b1.
        if b1 > 0:
            return (-np.inf, root)
        else:  # b1 < 0
            return (root, np.inf)

    # Case 3: b2 = 0, b1 = 0 (constant denominator, Type 0/Normal)
    else:
        if abs(b0) > tol:
            # Non-zero constant - infinite support
            return (-np.inf, np.inf)
        else:
            # All zero - undefined
            raise ValueError("Invalid Pearson system: all coefficients are zero")


def classify_pearson_type_from_params(b0: float, b1: float, b2: float) -> PearsonType:
    """
    Classify Pearson type from system parameters.

    This is the correct way to classify Pearson types, based on the
    structure of the denominator polynomial rather than ad-hoc rules.

    Parameters
    ----------
    b0, b1, b2 : float
        Pearson system denominator parameters

    Returns
    -------
    PearsonType
        The classified Pearson type
    """
    tol = 1e-12

    if abs(b2) < tol:
        if abs(b1) < tol:
            # Constant denominator
            return PearsonType.NORMAL  # Type 0
        else:
            # Linear denominator
            return PearsonType.III  # Type III (Gamma family)
    else:
        # Quadratic denominator - classify by discriminant
        discriminant = b1**2 - 4 * b0 * b2

        if discriminant < -tol:
            return PearsonType.IV  # No real roots
        elif abs(discriminant) < tol:
            return PearsonType.V  # One repeated root
        else:
            # Two real roots - classify by b2 sign in this module's convention.
            if b2 > tol:
                return PearsonType.I  # Finite support (Type I)
            else:
                return PearsonType.VI  # Semi-infinite support (Type VI)


def classify_pearson_type(mean: float, var: float, skew: float, kurt: float) -> PearsonType:
    """
    Classify Pearson type from moments using the proper system approach.

    Classification uses the coefficients of the Pearson differential equation.

    Parameters
    ----------
    mean, var, skew, kurt : float
        Distribution moments (kurt is Pearson's kurtosis, not excess)

    Returns
    -------
    PearsonType
        The classified Pearson type
    """
    try:
        params = moments_to_pearson_params(mean, var, skew, kurt)
        return classify_pearson_type_from_params(params["b0"], params["b1"], params["b2"])
    except MomentDomainError:
        # For invalid moments, fall back to normal
        return PearsonType.NORMAL
