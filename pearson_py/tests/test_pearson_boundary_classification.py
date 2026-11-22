"""Deterministic coverage of Pearson moment-region boundaries."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pearson_py import classify_type, fit, from_moments
from pearson_py.core._factory import PearsonType
from pearson_py.exceptions import MomentDomainError
from pearson_py.tests.pdf_moment_helpers import pearson_stats

pytestmark = pytest.mark.core


@pytest.mark.parametrize(
    ("beta1", "beta2", "expected"),
    [
        (0.0, 3.0, PearsonType.NORMAL),
        (0.0, 1.8, PearsonType.VIII),
        (0.0, 1.81, PearsonType.II),
        (0.0, 2.99, PearsonType.II),
        (0.0, 3.01, PearsonType.VII),
        (0.5, 2.0, PearsonType.I),
        (1.0, 4.5, PearsonType.III),
        (4.0, 9.0, PearsonType.X),
        (4.0, 15.0, PearsonType.IV),
        ((8.0 / 3.0) ** 2, 22.0, PearsonType.V),
        (4.0, 10.0, PearsonType.VI),
    ],
)
def test_classifier_region_atlas_is_independent_of_location_and_scale(
    beta1: float,
    beta2: float,
    expected: PearsonType,
) -> None:
    skew = math.sqrt(beta1)

    assert classify_type(0.0, 1.0, skew, beta2) == expected
    assert classify_type(7.5, 4.0, skew, beta2) == expected
    if skew != 0.0:
        assert classify_type(-3.0, 2.5, -skew, beta2) == expected


@pytest.mark.parametrize(
    ("beta1", "beta2", "expected"),
    [
        ((8.0 / 3.0) ** 2, 22.0 - 1.0e-5, PearsonType.VI),
        ((8.0 / 3.0) ** 2, 22.0, PearsonType.V),
        ((8.0 / 3.0) ** 2, 22.0 + 1.0e-5, PearsonType.IV),
        (1.0, 4.5 - 1.0e-5, PearsonType.I),
        (1.0, 4.5, PearsonType.III),
        (1.0, 4.5 + 1.0e-5, PearsonType.VI),
        (4.0, 9.0 - 1.0e-5, PearsonType.I),
        (4.0, 9.0, PearsonType.X),
        (4.0, 9.0 + 1.0e-5, PearsonType.VI),
    ],
)
def test_classifier_boundary_perturbations_have_explicit_types(
    beta1: float,
    beta2: float,
    expected: PearsonType,
) -> None:
    assert classify_type(1.0, 3.0, math.sqrt(beta1), beta2) == expected


def test_symmetric_bounded_uniform_boundary_has_documented_tolerance_band() -> None:
    assert classify_type(0.0, 1.0, 0.0, math.nextafter(1.8, 0.0)) == PearsonType.VIII
    assert classify_type(0.0, 1.0, 0.0, 1.8) == PearsonType.VIII
    assert classify_type(0.0, 1.0, 0.0, math.nextafter(1.8, math.inf)) == PearsonType.VIII
    assert classify_type(0.0, 1.0, 0.0, 1.800001) == PearsonType.II


@pytest.mark.parametrize("beta1", [0.1, 1.0, 4.0])
def test_classifier_rejects_moments_below_feasible_domain(beta1: float) -> None:
    with pytest.raises(MomentDomainError, match="Invalid moments"):
        classify_type(0.0, 1.0, math.sqrt(beta1), beta1 + 1.0 - 1.0e-4)


@pytest.mark.parametrize(
    ("mean", "variance", "skew", "kurtosis", "expected"),
    [
        (-2.0, 0.25, 0.0, 3.0, PearsonType.NORMAL),
        (1.5, 2.0, 0.0, 1.5, PearsonType.VIII),
        (-0.5, 3.0, 0.0, 2.5, PearsonType.II),
        (2.0, 5.0, 0.0, 6.0, PearsonType.VII),
        (1.0, 1.0, math.sqrt(0.5), 2.0, PearsonType.I),
        (-1.0, 2.5, 1.0, 4.5, PearsonType.III),
        (0.0, 1.0, 2.0, 9.0, PearsonType.X),
        (0.25, 4.0, 2.0, 15.0, PearsonType.IV),
        (0.4, 0.04, 8.0 / 3.0, 22.0, PearsonType.V),
        (-0.25, 1.5, 2.0, 10.0, PearsonType.VI),
    ],
)
def test_from_moments_constructs_representative_boundary_regions(
    mean: float,
    variance: float,
    skew: float,
    kurtosis: float,
    expected: PearsonType,
) -> None:
    dist = from_moments(mean, variance, skew, kurtosis)
    actual = getattr(dist, "kind", None)
    stats = pearson_stats(dist)

    assert actual == expected
    assert np.isclose(stats[0], mean, atol=1.0e-10)
    assert np.isclose(stats[1], variance, atol=1.0e-10)
    assert np.isclose(stats[2], skew, atol=1.0e-8)
    assert np.isclose(stats[3], kurtosis, atol=1.0e-8)


_VALID_MOMENTS = (0.0, 1.0, 0.5, 4.0)


@pytest.mark.parametrize("position", range(4))
@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_classifier_rejects_non_finite_moments(position: int, bad_value: float) -> None:
    moments = list(_VALID_MOMENTS)
    moments[position] = bad_value

    with pytest.raises(MomentDomainError, match="must be finite"):
        classify_type(*moments)
    with pytest.raises(MomentDomainError, match="must be finite"):
        from_moments(*moments)


@pytest.mark.parametrize("variance", [0.0, -1.0e-12, -5.0])
def test_classifier_rejects_non_positive_variance(variance: float) -> None:
    with pytest.raises(MomentDomainError, match="Variance must be positive"):
        classify_type(0.0, variance, 0.0, 3.0)
    with pytest.raises(MomentDomainError, match="Variance must be positive"):
        from_moments(0.0, variance, 0.0, 3.0)


def test_classifier_rejects_overflowing_moments_instead_of_guessing() -> None:
    # beta1 = 1e100 and beta2 = 1e300 are individually finite, but the kappa
    # numerator and denominator both overflow, giving kappa = inf/inf = nan.
    with pytest.raises(MomentDomainError, match="indeterminate Pearson kappa"):
        classify_type(0.0, 1.0, 1.0e50, 1.0e300)


def test_fit_rejects_non_finite_data() -> None:
    data = np.array([1.0, 2.0, math.nan, 4.0])
    with pytest.raises(ValueError, match="finite"):
        fit(data)


def test_fit_rejects_too_few_observations() -> None:
    with pytest.raises(ValueError, match="at least 2 observations"):
        fit(np.array([], dtype=float))
    with pytest.raises(ValueError, match="at least 2 observations"):
        fit(np.array([1.0]))


def test_fit_rejects_constant_data_via_variance_domain() -> None:
    # scipy.stats.skew warns about catastrophic cancellation on constant data
    # before the sample variance reaches the domain check.
    with pytest.warns(RuntimeWarning):
        with pytest.raises(MomentDomainError, match="Variance must be positive"):
            fit(np.full(50, 3.25))
