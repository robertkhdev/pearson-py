"""Regression tests for beta-backed bounded Pearson numerical helpers."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest
from scipy.special import betaincc
from scipy.stats import beta as scipy_beta

from pearson_py.types._beta_numerics import (
    BetaQuantilePrecisionWarning,
    beta_ppf_warning_threshold,
    stable_beta_sf_standardized,
)
from pearson_py.types.type1_beta import Type1BetaSpec
from pearson_py.types.type2_symmetric_beta import Type2SymmetricBetaSpec
from pearson_py.types.type8_ushaped import Type8Spec
from pearson_py.types.type9_onesided import Type9Spec
from pearson_py.types.type12_betalogistic import Type12Spec

pytestmark = pytest.mark.numerical

ENDPOINT_QUANTILES = (
    1e-16,
    1e-12,
    1e-8,
    1e-4,
    0.001,
    0.05,
    0.5,
    0.95,
    0.999,
    1.0 - 1e-8,
    1.0 - 1e-12,
    1.0 - 1e-16,
)


@dataclass(frozen=True)
class EndpointCase:
    name: str
    factory: Callable[[], object]


ENDPOINT_CASES = (
    EndpointCase(
        "Type I tiny asymmetric beta", lambda: Type1BetaSpec(a=0.05, b=0.10, loc=-2.0, scale=5.0)
    ),
    EndpointCase(
        "Type I shifted severe endpoint beta",
        lambda: Type1BetaSpec(a=0.15, b=0.20, loc=-3.0, scale=7.0),
    ),
    EndpointCase(
        "Type II near-uniform symmetric beta", lambda: Type2SymmetricBetaSpec(m=0.05, a=2.0)
    ),
    EndpointCase("Type VIII U-shaped beta", lambda: Type8Spec(m=0.05, a=1.0)),
    EndpointCase("Type VIII severe symmetric endpoint beta", lambda: Type8Spec(m=0.12, a=1.5)),
    EndpointCase("Type IX one-sided beta", lambda: Type9Spec(m=0.05, a=2.0, loc=1.0)),
    EndpointCase("Type IX shifted upper endpoint beta", lambda: Type9Spec(m=0.15, a=4.0, loc=6.0)),
    EndpointCase(
        "Type XII tiny asymmetric beta", lambda: Type12Spec(m=0.05, n=0.10, lambda_=2.0, sigma=3.0)
    ),
    EndpointCase(
        "Type XII shifted severe endpoint beta",
        lambda: Type12Spec(m=0.20, n=0.35, lambda_=1.0, sigma=3.0),
    ),
)


def _support(dist) -> tuple[float, float]:
    if hasattr(dist, "_get_support"):
        return tuple(float(value) for value in dist._get_support())
    return tuple(float(value) for value in dist.support())


def _roundtrip_error(dist, q: float, x: float) -> float:
    value = float(dist.cdf(float(x)))
    if not np.isfinite(value):
        return float("inf")
    return abs(value - q)


def _candidate_values(lower: float, upper: float, x: float) -> list[float]:
    raw = [
        lower,
        np.nextafter(lower, upper),
        np.nextafter(x, lower),
        x,
        np.nextafter(x, upper),
        np.nextafter(upper, lower),
        upper,
    ]
    values = []
    for value in raw:
        value = float(value)
        if np.isfinite(value) and lower <= value <= upper and value not in values:
            values.append(value)
    return values


@pytest.mark.parametrize("case", ENDPOINT_CASES, ids=lambda case: case.name)
@pytest.mark.parametrize("q", ENDPOINT_QUANTILES)
def test_beta_endpoint_quantiles_are_best_representable_or_warn(
    case: EndpointCase, q: float
) -> None:
    dist = case.factory()
    lower, upper = _support(dist)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        x = float(dist.ppf(q))

    candidates = _candidate_values(lower, upper, x)
    returned_error = _roundtrip_error(dist, q, x)
    best_error = min(_roundtrip_error(dist, q, candidate) for candidate in candidates)
    precision_warnings = [
        warning for warning in record if issubclass(warning.category, BetaQuantilePrecisionWarning)
    ]

    assert lower <= x <= upper
    assert returned_error <= best_error + 1.0e-14

    should_warn = best_error > beta_ppf_warning_threshold(q)
    if should_warn:
        assert precision_warnings, (case.name, q, best_error)
        assert "float64_resolution=" in str(precision_warnings[-1].message)
    else:
        assert not precision_warnings, (case.name, q, [str(w.message) for w in precision_warnings])


def test_stable_beta_sf_uses_complement_for_right_tail_precision() -> None:
    a = 0.8125
    b = 0.1875
    t = np.nextafter(1.0, 0.0)

    sf = stable_beta_sf_standardized(a, b, t)

    assert sf == pytest.approx(float(betaincc(a, b, t)), rel=0.0, abs=1e-17)
    assert sf > 0.0


def test_type_i_quantile_warning_identifies_support_resolution_limit() -> None:
    # Parameters are authored directly; the target probability is generated
    # from scipy's beta formula at the first physical float, not a data table.
    dist = Type1BetaSpec(a=0.0625, b=0.1875, loc=0.625, scale=2.125)
    lower, upper = dist._get_support()
    first_x = np.nextafter(lower, upper)
    reference = scipy_beta(dist.a, dist.b, loc=dist.loc, scale=dist.scale)
    q = 0.65 * reference.cdf(first_x)
    with pytest.warns(BetaQuantilePrecisionWarning, match="below_first_support_float"):
        x = dist.ppf(q)
    assert x == first_x
    assert abs(dist.cdf(x) - q) < abs(dist.cdf(lower) - q)


def test_type_i_quantile_below_first_float_returns_best_representable_endpoint() -> None:
    dist = Type1BetaSpec(a=0.03125, b=0.375, loc=-0.875, scale=4.25)
    lower, upper = dist._get_support()
    first_x = np.nextafter(lower, upper)
    reference = scipy_beta(dist.a, dist.b, loc=dist.loc, scale=dist.scale)
    q = 0.25 * reference.cdf(first_x)
    with pytest.warns(BetaQuantilePrecisionWarning):
        x = dist.ppf(q)
    assert x == lower
    assert abs(dist.cdf(x) - q) < abs(dist.cdf(first_x) - q)


def test_extreme_type_i_regression_uses_best_representable_endpoint() -> None:
    dist = Type1BetaSpec(a=0.21875, b=0.03125, loc=-0.875, scale=6.625)
    lower, upper = dist._get_support()
    last_x = np.nextafter(upper, lower)
    assert dist.cdf(lower) == pytest.approx(0)
    assert dist.sf(lower) == pytest.approx(1)
    assert dist.cdf(upper) == pytest.approx(1)
    assert dist.sf(upper) == pytest.approx(0)
    q10 = dist.ppf(0.1)
    with pytest.warns(BetaQuantilePrecisionWarning):
        q99 = dist.ppf(0.99)
    assert lower < q10 < upper
    assert q99 == upper
    assert abs(dist.cdf(q10) - 0.1) < abs(dist.cdf(upper) - 0.1)
    assert abs(dist.cdf(q99) - 0.99) < abs(dist.cdf(last_x) - 0.99)


def test_type_xii_cdf_and_sf_clamp_finite_support_endpoints() -> None:
    dist = Type12Spec(m=0.05, n=0.10, lambda_=2.0, sigma=3.0)
    lower, upper = dist._get_support()
    points = np.array([lower, np.nextafter(lower, upper), np.nextafter(upper, lower), upper])

    assert dist.cdf(lower) == pytest.approx(0.0)
    assert dist.sf(lower) == pytest.approx(1.0)
    assert dist.cdf(upper) == pytest.approx(1.0)
    assert dist.sf(upper) == pytest.approx(0.0)
    assert np.allclose(dist.cdf_vec(points), [dist.cdf(float(x)) for x in points])
    assert np.allclose(dist.sf_vec(points), [dist.sf(float(x)) for x in points])


def test_type_ii_endpoint_quantiles_do_not_warn_when_representable() -> None:
    dist = Type2SymmetricBetaSpec(m=0.05, a=2.0)
    lower, upper = dist._get_support()
    points = np.array([lower, np.nextafter(lower, upper), 0.0, np.nextafter(upper, lower), upper])

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        q05 = dist.ppf(0.05)
        q50 = dist.ppf(0.50)
        q95 = dist.ppf(0.95)

    assert not [
        warning for warning in record if issubclass(warning.category, BetaQuantilePrecisionWarning)
    ]
    assert lower < q05 < q50 < q95 < upper
    assert np.all(np.diff(dist.cdf_vec(points)) >= 0.0)
    assert dist.cdf(lower) == pytest.approx(0.0)
    assert dist.sf(upper) == pytest.approx(0.0)


def test_type_viii_endpoint_warning_identifies_first_float_resolution_limit() -> None:
    dist = Type8Spec(m=0.05, a=1.0)
    lower, upper = dist._get_support()
    first_x = np.nextafter(lower, upper)

    with pytest.warns(BetaQuantilePrecisionWarning, match="below_first_support_float"):
        x = dist.ppf(0.05)

    assert x == first_x
    assert abs(dist.cdf(x) - 0.05) < abs(dist.cdf(lower) - 0.05)


def test_type_ix_endpoint_quantile_warns_when_best_representable_support_is_imprecise() -> None:
    dist = Type9Spec(m=0.05, a=2.0, loc=1.0)
    lower, upper = dist._get_support()
    last_x = np.nextafter(upper, lower)

    with pytest.warns(BetaQuantilePrecisionWarning, match="above_last_support_float"):
        x = dist.ppf(0.95)

    assert x == upper
    assert lower < last_x < upper
    assert abs(dist.cdf(x) - 0.95) < abs(dist.cdf(last_x) - 0.95)


@pytest.mark.parametrize("a,b", [(0.046875, 0.078125), (0.0625, 0.09375), (0.015625, 0.0625)])
def test_right_tail_inverse_does_not_stop_at_absolute_coordinate_tolerance(a, b):
    law = Type1BetaSpec(a=a, b=b, loc=0.625, scale=2.375)
    q = 0.99
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BetaQuantilePrecisionWarning)
        x = law.ppf(q)
    lower, upper = law._get_support()
    candidates = _candidate_values(lower, upper, x)
    assert abs(law.cdf(x) - q) <= min(abs(law.cdf(value) - q) for value in candidates) + 1e-14
    # All authored shapes put the exact root beyond the last physical float.
    # A standardized absolute root tolerance previously stopped many ulps away.
    assert x >= np.nextafter(upper, lower)


def test_float_lattice_search_handles_affine_plateaus():
    from pearson_py.types._beta_numerics import best_representable_quantile

    calls = []

    def cdf(value):
        calls.append(value)
        return (value + 1) / 2

    x = best_representable_quantile(0.005, -1, 1, cdf)
    assert abs(cdf(x) - 0.005) < 1e-16
    assert len(calls) <= 70


@pytest.mark.parametrize("probability", [1e-20, 1e-100, 1e-300])
def test_physical_upper_tail_coordinate_and_isf_retain_small_probabilities(probability):
    # Uniform[-1,0] has exactly SF(x)=-x; all these physical quantiles exist.
    law = Type1BetaSpec(a=1, b=1, loc=-1, scale=1)
    assert law.sf(-probability) == pytest.approx(probability, rel=1e-13, abs=0)
    value = law.isf(probability)
    assert value == pytest.approx(-probability, rel=1e-13, abs=0)
    assert law.sf(value) == pytest.approx(probability, rel=1e-13, abs=0)


def test_imbalanced_beta_cdf_is_monotone_across_the_tail_series_switch():
    import mpmath as mp

    from pearson_py import PearsonType, get_dist

    dist = get_dist(PearsonType.I, a=0.1, b=20_000_000)
    x = np.array([1e-10, 1e-8, 1e-7, 2e-7, 5e-7, 1e-6])
    with mp.workdps(60):
        expected = [float(mp.betainc(0.1, 20_000_000, 0, t, regularized=True)) for t in x]
    np.testing.assert_allclose(dist.cdf(x), expected, rtol=2e-13)
    assert np.all(np.diff(dist.cdf(x)) >= 0)
    np.testing.assert_allclose(dist.cdf(x) + dist.sf(x), 1, atol=2e-14)
    np.testing.assert_allclose(dist.ppf(expected[:-1]), x[:-1], rtol=2e-8, atol=0)


def test_bounded_beta_log_tails_survive_probability_underflow():
    from pearson_py import PearsonType, from_moments, get_dist

    x = np.array([0.9999, 0.99999, np.nextafter(1.0, 0.0)])
    lower = 1 - x
    for a, b, method, points in [(1, 100, "logsf", x), (100, 1, "logcdf", lower)]:
        explicit = get_dist(PearsonType.I, a=a, b=b)
        np.testing.assert_allclose(
            getattr(explicit, method)(points), 100 * np.log(lower), rtol=1e-13
        )
    # For beta(a,2), I_x = x^a (a+1-a*x).
    points = np.array([1e-4, 1e-6])
    target = 100 * np.log(points) + np.log(101 - 100 * points)
    np.testing.assert_allclose(
        get_dist(PearsonType.I, a=100, b=2).logcdf(points), target, atol=2e-11
    )
    ref = scipy_beta(100, 2)
    m, v, s, k = ref.stats(moments="mvsk")
    recovered = from_moments(m, v, s, k + 3, bounds=(0, 1))
    np.testing.assert_allclose(recovered.logcdf(points), target, atol=1e-8)


def test_interior_probability_survives_underflow_of_scaled_coordinate():
    from pearson_py import PearsonType, get_dist

    x = np.nextafter(0.0, 1.0)
    expected = np.sqrt(x) / np.sqrt(10.0)
    dist = get_dist(PearsonType.I, a=0.5, b=1, scale=10)
    assert dist.cdf(x) == pytest.approx(expected, rel=1e-12, abs=0)
    assert dist.logsf(x) == pytest.approx(-expected, rel=1e-12, abs=0)
