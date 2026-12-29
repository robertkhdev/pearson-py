"""Capped research-oracle checks using independent PDF quadrature."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pytest
from scipy.integrate import quad

from pearson_py.distributions import (
    Normal,
    TypeI,
    TypeIII,
    TypeIV,
    TypeV,
    TypeVI,
    TypeVIII,
    TypeXII,
)
from pearson_py.tests.pdf_moment_helpers import (
    PDF_MOMENT_TOLERANCES,
    numerical_pdf_moments,
    pdf_moment_tolerance_profile,
    pearson_stats,
)

pytestmark = [pytest.mark.core, pytest.mark.reference]


@dataclass(frozen=True)
class OracleCase:
    name: str
    dist: object


ORACLE_CASES = [
    OracleCase("Normal", Normal(loc=0.5, scale=1.25)),
    OracleCase("TypeI regular", TypeI(2.5, 3.5, loc=-1.0, scale=4.0)),
    OracleCase("TypeI endpoint-singular", TypeI(0.95, 0.95, loc=-1.0, scale=2.0)),
    OracleCase("TypeIII", TypeIII(4.0, loc=-2.0, scale=1.5)),
    OracleCase("TypeIV", TypeIV(4.0, 0.5, loc=0.25, scale=1.5)),
    OracleCase("TypeV", TypeV(8.0, loc=0.25, scale=2.0)),
    OracleCase("TypeVI", TypeVI(3.0, 6.0, loc=-1.0, scale=2.0)),
    OracleCase("TypeVIII", TypeVIII(0.95, loc=0.0, scale=2.0)),
    OracleCase("TypeXII", TypeXII(3.0, 4.0, loc=0.0, scale=1.0)),
]

HIGH_PRECISION_ORACLE_CASES = [
    OracleCase("TypeIV adaptive", TypeIV(4.0, 0.5, loc=0.25, scale=1.5)),
    OracleCase("TypeV adaptive", TypeV(8.0, loc=0.25, scale=2.0)),
    OracleCase("TypeVI adaptive", TypeVI(3.0, 6.0, loc=-1.0, scale=2.0)),
    OracleCase("TypeVIII adaptive", TypeVIII(0.95, loc=0.0, scale=2.0)),
    OracleCase("TypeXII adaptive", TypeXII(3.0, 4.0, loc=0.0, scale=1.0)),
]


def adaptive_quad_pdf_moments(dist) -> tuple[float, float, float, float, float]:
    """Independent adaptive quadrature path for a small curated oracle set."""
    lower, upper = dist.support()
    raw = []
    for power in range(5):
        value, estimate = quad(
            lambda x, power=power: (x**power) * float(dist.pdf(x)),
            lower,
            upper,
            epsabs=1.0e-8,
            epsrel=1.0e-8,
            limit=300,
        )
        assert np.isfinite(estimate) and estimate <= 1e-8 * max(1, abs(value))
        raw.append(float(value))

    mass, raw1, raw2, raw3, raw4 = raw
    mean = raw1 / mass
    centered2 = raw2 - 2.0 * mean * raw1 + mean**2 * mass
    var = centered2 / mass
    centered3 = raw3 - 3.0 * mean * raw2 + 3.0 * mean**2 * raw1 - mean**3 * mass
    centered4 = (
        raw4 - 4.0 * mean * raw3 + 6.0 * mean**2 * raw2 - 4.0 * mean**3 * raw1 + mean**4 * mass
    )
    skew = centered3 / mass / (var**1.5)
    kurt = centered4 / mass / (var**2)
    return mass, mean, var, skew, kurt


@pytest.mark.parametrize("case", ORACLE_CASES, ids=lambda case: case.name)
def test_capped_pdf_quadrature_recovers_public_distribution_moments(case: OracleCase) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mass, mean, var, skew, kurt = numerical_pdf_moments(case.dist)

    expected_mean, expected_var, expected_skew, expected_kurt = pearson_stats(case.dist)

    assert np.isclose(mass, 1.0, rtol=0, atol=PDF_MOMENT_TOLERANCES["mass"]), case.name
    assert np.isclose(mean, expected_mean, rtol=0, atol=PDF_MOMENT_TOLERANCES["mean"]), case.name
    assert np.isclose(var, expected_var, rtol=0, atol=PDF_MOMENT_TOLERANCES["var"]), case.name
    assert np.isclose(skew, expected_skew, rtol=0, atol=PDF_MOMENT_TOLERANCES["skew"]), case.name
    assert np.isclose(kurt, expected_kurt, rtol=0, atol=PDF_MOMENT_TOLERANCES["kurt"]), case.name


@pytest.mark.parametrize("case", ORACLE_CASES, ids=lambda case: case.name)
def test_pdf_moment_profile_records_family_specific_context(case: OracleCase) -> None:
    profile = pdf_moment_tolerance_profile(case.dist)

    assert profile.pearson_type
    assert profile.support_category in {"finite", "lower_finite", "upper_finite", "unbounded"}
    assert profile.tail_severity in {"regular", "moderate", "heavy", "infinite_moment", "unknown"}
    assert profile.endpoint_singularity in {"none", "lower", "upper", "both"}
    assert profile.tolerances == PDF_MOMENT_TOLERANCES


@pytest.mark.parametrize("case", HIGH_PRECISION_ORACLE_CASES, ids=lambda case: case.name)
def test_adaptive_quad_oracle_matches_public_moments_for_hard_families(case: OracleCase) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mass, mean, var, skew, kurt = adaptive_quad_pdf_moments(case.dist)

    expected_mean, expected_var, expected_skew, expected_kurt = pearson_stats(case.dist)

    assert np.isclose(mass, 1.0, rtol=0, atol=1.0e-7), case.name
    assert np.isclose(mean, expected_mean, rtol=0, atol=1.0e-7), case.name
    assert np.isclose(var, expected_var, rtol=0, atol=1.0e-6), case.name
    assert np.isclose(skew, expected_skew, rtol=0, atol=1.0e-5), case.name
    assert np.isclose(kurt, expected_kurt, rtol=0, atol=1.0e-4), case.name
