"""
Data fitting functions for Pearson distributions.
"""

import numpy as np
from scipy import stats

from ..exceptions import MomentDomainError, UnsupportedTypeError
from ._factory import PearsonType

__all__ = ["fit_l_moments", "fit_maximum_likelihood", "fit_method_of_moments"]


ArrayLike = np.ndarray | list


def fit_method_of_moments(data: ArrayLike) -> tuple[float, float, float, float]:
    """
    Fit distribution using method of moments.

    Parameters
    ----------
    data : array_like
        Input data

    Returns
    -------
    tuple
        (mean, variance, skewness, kurtosis) - Pearson's kurtosis
    """
    data = np.asarray(data)

    # Two distinct observations give equality in Pearson's moment inequality.
    # Check the sample itself before rounding skewness and kurtosis separately.
    lower, upper = np.min(data), np.max(data)
    if lower < upper and np.all((data == lower) | (data == upper)):
        raise MomentDomainError("A two-point sample has no continuous Pearson moment fit")

    mean = float(np.mean(data))
    variance = float(np.var(data, ddof=1))
    skewness = float(stats.skew(data))
    kurtosis = float(stats.kurtosis(data, fisher=False))  # Pearson's kurtosis

    return mean, variance, skewness, kurtosis


def fit_maximum_likelihood(data: ArrayLike, ptype: PearsonType) -> dict:
    """
    Fit distribution using maximum likelihood estimation.

    MLE fitting is intentionally unsupported in the current validation-first
    library. The public API raises UnsupportedTypeError rather than silently
    falling back to another estimator.

    Parameters
    ----------
    data : array_like
        Input data
    ptype : PearsonType
        The Pearson distribution type to fit

    Returns
    -------
    dict
        Fitted parameters

    Raises
    ------
    UnsupportedTypeError
        If MLE is not implemented for this type
    """
    # TODO: Implement MLE for each Pearson type
    raise UnsupportedTypeError(f"MLE fitting not yet implemented for {ptype}")


def fit_l_moments(data: ArrayLike) -> tuple[float, float, float, float]:
    """
    Fit distribution using L-moments method.

    Parameters
    ----------
    data : array_like
        Input data

    Returns
    -------
    tuple
        (mean, variance, skewness, kurtosis) estimated from L-moments

    Notes
    -----
    This is a placeholder. It currently returns method-of-moments estimates and
    should not be interpreted as true L-moment fitting.
    """
    # TODO: Implement when scipy.stats.lmoments is available
    # For now, fallback to method of moments
    return fit_method_of_moments(data)
