"""Pearson-system coefficient and conversion consistency tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pearson_py import PearsonType
from pearson_py.core._moments import (
    pearson_coefficients_from_variance,
)
from pearson_py.exceptions import MomentDomainError
from pearson_py.param_conversion import (
    pearson_coefficients_from_stddev,
)
from pearson_py.tests._pearson_system import (
    classify_pearson_type,
    classify_pearson_type_from_params,
    moments_to_pearson_params,
    pearson_support_bounds,
)

pytestmark = pytest.mark.core


COEFFICIENT_CASES = [
    (0.0, 1.0, 0.5, 2.5, PearsonType.I),
    (0.0, 2.0, math.sqrt(2.0), 6.0, PearsonType.III),
    (0.0, 1.0, 2.0, 15.0, PearsonType.IV),
    (0.0, 1.0, 2.0, 10.0, PearsonType.VI),
]


@pytest.mark.parametrize(
    "mean,variance,skew,kurtosis",
    [
        (0.0, 1.0, 0.0, 3.0),
        (2.0, 2.0, math.sqrt(2.0), 6.0),
        (-1.5, 0.75, -0.5, 3.25),
    ],
)
def test_top_level_param_conversion_delegates_to_canonical_variance_api(
    mean: float,
    variance: float,
    skew: float,
    kurtosis: float,
) -> None:
    expected = pearson_coefficients_from_variance(mean, variance, skew, kurtosis)
    actual = pearson_coefficients_from_stddev(mean, math.sqrt(variance), skew, kurtosis)

    assert actual == pytest.approx(expected, abs=1e-12)


def test_shifted_normal_coefficient_api_uses_the_declared_scale() -> None:
    expected = {"a1": -1.0, "a0": 7.0, "b2": 0.0, "b1": 0.0, "b0": 9.0}
    assert pearson_coefficients_from_stddev(7, 3, 0, 3) == expected
    assert pearson_coefficients_from_variance(7, 9, 0, 3) == expected


@pytest.mark.parametrize("std_dev", [0.0, -1.0, math.nan, math.inf, -math.inf])
def test_converter_rejects_invalid_standard_deviation(std_dev):
    with pytest.raises(MomentDomainError, match="std_dev"):
        pearson_coefficients_from_stddev(0.0, std_dev, 0.0, 3.0)


@pytest.mark.parametrize("std_dev", [1e-200, 1e200])
def test_converter_rejects_unrepresentable_variance(std_dev):
    with pytest.raises(MomentDomainError, match="std_dev squared"):
        pearson_coefficients_from_stddev(0.0, std_dev, 0.0, 3.0)


@pytest.mark.parametrize("std_dev", [2.0**-537, 2.0**511])
def test_extreme_representable_normal_variance_retains_its_scale(std_dev):
    variance = std_dev * std_dev
    assert pearson_coefficients_from_stddev(1e200, std_dev, 0.0, 3.0) == {
        "a1": -1.0,
        "a0": 1e200,
        "b2": 0.0,
        "b1": 0.0,
        "b0": variance,
    }


@pytest.mark.parametrize("index", [0, 2, 3], ids=["mean", "skewness", "kurtosis"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_converter_rejects_nonfinite_shape_or_location(index, value):
    args = [0.0, 1.0, 0.0, 3.0]
    args[index] = value
    with pytest.raises(MomentDomainError, match="finite"):
        pearson_coefficients_from_stddev(*args)


@pytest.mark.parametrize("variance", [0.0, -1.0, math.nan, math.inf])
def test_variance_entry_point_rejects_invalid_variance(variance):
    with pytest.raises(MomentDomainError, match=r"finite|positive"):
        pearson_coefficients_from_variance(0.0, variance, 0.0, 3.0)


def test_converter_rejects_unrepresentable_polynomial():
    with pytest.raises(MomentDomainError, match="coefficients"):
        pearson_coefficients_from_stddev(1e200, 1, 0, 4)


def test_standard_normal_coefficients_are_hand_checkable() -> None:
    canonical = pearson_coefficients_from_variance(0.0, 1.0, 0.0, 3.0)
    assert canonical == pytest.approx({"a1": -1.0, "a0": 0.0, "b2": 0.0, "b1": 0.0, "b0": 1.0})


@pytest.mark.parametrize("mean,variance,skew,kurtosis,expected_type", COEFFICIENT_CASES)
def test_pearson_coefficient_conventions_are_consistent(
    mean: float,
    variance: float,
    skew: float,
    kurtosis: float,
    expected_type: PearsonType,
) -> None:
    centered = moments_to_pearson_params(mean, variance, skew, kurtosis)
    canonical = pearson_coefficients_from_variance(mean, variance, skew, kurtosis)
    assert canonical["b0"] == pytest.approx(-centered["b0"], abs=1e-12)
    assert canonical["b1"] == pytest.approx(-centered["b1"], abs=1e-12)
    assert canonical["b2"] == pytest.approx(-centered["b2"], abs=1e-12)
    assert classify_pearson_type_from_params(**centered) == expected_type


@pytest.mark.parametrize(
    "moments,expected_type,expected_support",
    [
        ((0.0, 1.0, 0.5, 2.5), PearsonType.I, "finite"),
        ((0.0, 1.0, 2.0, 15.0), PearsonType.IV, "unbounded"),
        ((0.0, 1.0, 2.0, 10.0), PearsonType.VI, "semi_infinite"),
    ],
)
def test_support_bounds_follow_coefficient_type(
    moments: tuple[float, float, float, float],
    expected_type: PearsonType,
    expected_support: str,
) -> None:
    params = moments_to_pearson_params(*moments)
    lower, upper = pearson_support_bounds(**params)

    assert classify_pearson_type_from_params(**params) == expected_type
    if expected_support == "finite":
        assert np.isfinite(lower) and np.isfinite(upper)
    elif expected_support == "semi_infinite":
        assert np.isfinite(lower) != np.isfinite(upper)
    else:
        assert np.isneginf(lower) and np.isposinf(upper)


def test_pearson_system_domain_errors_and_invalid_fallback() -> None:
    with pytest.raises(MomentDomainError, match="Variance"):
        moments_to_pearson_params(0.0, 0.0, 0.0, 3.0)
    with pytest.raises(MomentDomainError, match="Invalid moments"):
        moments_to_pearson_params(0.0, 1.0, 1.0, 1.5)
    with pytest.raises(MomentDomainError, match="Degenerate"):
        moments_to_pearson_params(0.0, 1.0, 1.0, 3.0)

    assert classify_pearson_type(0.0, -1.0, 0.0, 3.0) == PearsonType.NORMAL
