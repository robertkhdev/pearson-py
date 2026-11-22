"""High-precision formula oracles for curated Pearson hard cases."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from pearson_py.tests.high_precision_oracles import HIGH_PRECISION_CASES, HighPrecisionOracleCase
from pearson_py.tests.pdf_moment_helpers import pearson_stats
from pearson_py.types._beta_numerics import BetaQuantilePrecisionWarning, beta_ppf_warning_threshold

pytestmark = [pytest.mark.reference, pytest.mark.numerical]

MOMENT_ATOLS = {
    "mean": 1.0e-8,
    "var": 1.0e-7,
    "skew": 1.0e-6,
    "kurt": 1.0e-5,
}


def _cdf_atol(case: HighPrecisionOracleCase) -> float:
    return 1.0e-5 if case.pearson_type == "IV" else 1.0e-8


@pytest.mark.parametrize("case", HIGH_PRECISION_CASES, ids=lambda case: case.name)
def test_high_precision_oracle_moments_match_public_stats(case: HighPrecisionOracleCase) -> None:
    dist = case.dist_factory()
    expected = tuple(float(value) for value in case.moments)
    actual = tuple(float(value) for value in pearson_stats(dist))

    assert actual[0] == pytest.approx(expected[0], abs=MOMENT_ATOLS["mean"])
    assert actual[1] == pytest.approx(expected[1], abs=MOMENT_ATOLS["var"])
    assert actual[2] == pytest.approx(expected[2], abs=MOMENT_ATOLS["skew"])
    assert actual[3] == pytest.approx(expected[3], abs=MOMENT_ATOLS["kurt"])


@pytest.mark.parametrize("case", HIGH_PRECISION_CASES, ids=lambda case: case.name)
def test_high_precision_oracle_pdf_and_cdf_values_match_public_methods(
    case: HighPrecisionOracleCase,
) -> None:
    dist = case.dist_factory()

    for x in case.cdf_points:
        assert float(dist.pdf(x)) == pytest.approx(float(case.pdf(x)), abs=1.0e-8), (case.name, x)
        assert float(dist.cdf(x)) == pytest.approx(float(case.cdf(x)), abs=_cdf_atol(case)), (
            case.name,
            x,
        )


@pytest.mark.parametrize("case", HIGH_PRECISION_CASES, ids=lambda case: case.name)
def test_high_precision_oracle_ppf_cdf_roundtrips_are_documented(
    case: HighPrecisionOracleCase,
) -> None:
    dist = case.dist_factory()

    for q in case.quantiles:
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            x = float(dist.ppf(q))

        oracle_q = float(case.cdf(x))
        roundtrip_error = abs(oracle_q - q)
        precision_warnings = [
            warning
            for warning in record
            if issubclass(warning.category, BetaQuantilePrecisionWarning)
        ]

        if roundtrip_error <= max(_cdf_atol(case), beta_ppf_warning_threshold(q)):
            assert not precision_warnings or "float64_resolution" in str(
                precision_warnings[-1].message
            )
            continue

        assert precision_warnings, (case.name, q, roundtrip_error)
        assert "float64_resolution=" in str(precision_warnings[-1].message)


@pytest.mark.parametrize("case", HIGH_PRECISION_CASES, ids=lambda case: case.name)
def test_high_precision_oracle_endpoint_adjacent_cdf_values(case: HighPrecisionOracleCase) -> None:
    dist = case.dist_factory()
    lower, upper = dist.support()
    if not (np.isfinite(lower) and np.isfinite(upper)):
        return

    points = (np.nextafter(lower, upper), np.nextafter(upper, lower))
    for x in points:
        public_cdf = float(dist.cdf(x))
        oracle_cdf = float(case.cdf(float(x)))
        error = abs(public_cdf - oracle_cdf)

        if error <= _cdf_atol(case):
            continue

        # Documented escape hatch for the singular-beta-endpoint families:
        # Types I/VIII/IX/XII can have integrable pole densities at the
        # support endpoints, where the CDF at nextafter(endpoint) changes by
        # more than float64 x-resolution can represent, so the public CDF is
        # precision-limited there. 1e-2 is the documented bound; see
        # docs/NUMERICAL_VALIDATION.md (Endpoint Quantiles).
        assert case.pearson_type in {"I", "VIII", "IX", "XII"}
        assert error <= 1.0e-2
