"""Property-based invariants for public Pearson distribution construction."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from pearson_py.api import classify_type, from_moments
from pearson_py.core._factory import PearsonType
from pearson_py.exceptions import MomentDomainError
from pearson_py.types._beta_numerics import BetaQuantilePrecisionWarning

pytestmark = [pytest.mark.property, pytest.mark.numerical]


finite_mean = st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False)
positive_var = st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False)


@st.composite
def constructible_moments(draw):
    """Generate valid moment tuples across the Pearson moment plane.

    The first four families are analytically stable regions; the last three
    reach the skewed finite-support (Type I, including endpoint-singular
    shapes), heavy-tail Type IV, and beta-prime Type VI regions that the
    original strategy never exercised. Region membership for those is
    enforced with the classifier itself, so every drawn tuple must
    construct.
    """
    mean = draw(finite_mean)
    var = draw(positive_var)
    family = draw(
        st.sampled_from(
            [
                "normal",
                "symmetric_finite",
                "student_t",
                "gamma",
                "skewed_beta",
                "heavy_type_iv",
                "type_vi",
            ]
        )
    )

    if family == "normal":
        return mean, var, 0.0, 3.0

    if family == "symmetric_finite":
        kurt = draw(st.floats(min_value=1.2, max_value=2.8, allow_nan=False, allow_infinity=False))
        assume(abs(kurt - 1.8) > 1e-6)
        return mean, var, 0.0, kurt

    if family == "student_t":
        kurt = draw(st.floats(min_value=3.2, max_value=9.0, allow_nan=False, allow_infinity=False))
        return mean, var, 0.0, kurt

    if family == "gamma":
        gamma_shape = draw(
            st.floats(min_value=1.25, max_value=25.0, allow_nan=False, allow_infinity=False)
        )
        skew = 2.0 / math.sqrt(gamma_shape)
        kurt = 3.0 + 6.0 / gamma_shape
        return mean, var, skew, kurt

    if family == "skewed_beta":
        # Below the Type III line: skewed finite-support betas. The kurt
        # floor stays 0.35 above the skew^2 + 1 boundary: closer in, the
        # beta becomes so endpoint-singular that interior quantiles land on
        # endpoint-adjacent floats where the density pole is legitimately
        # infinite (found by Hypothesis at (0.0, 1.0, 1.5, 3.375)). That
        # regime is covered by the curated endpoint-pathology suites
        # (test_beta_numerics, test_high_precision_oracles), not here.
        skew = draw(st.floats(min_value=0.3, max_value=1.8, allow_nan=False, allow_infinity=False))
        kurt = draw(
            st.floats(
                min_value=skew * skew + 1.35,
                max_value=3.0 + 1.5 * skew * skew - 0.05,
                allow_nan=False,
                allow_infinity=False,
            )
        )
        assume(classify_type(mean, var, skew, kurt) == PearsonType.I)
        return mean, var, skew, kurt

    if family == "heavy_type_iv":
        # Above the Type V curve: skewed unbounded heavy tails.
        skew = draw(st.floats(min_value=0.2, max_value=1.5, allow_nan=False, allow_infinity=False))
        kurt = draw(
            st.floats(
                min_value=3.0 + 1.5 * skew * skew + 0.5,
                max_value=40.0,
                allow_nan=False,
                allow_infinity=False,
            )
        )
        assume(classify_type(mean, var, skew, kurt) == PearsonType.IV)
        return mean, var, skew, kurt

    # type_vi: between the Type III line and the Type V curve.
    skew = draw(st.floats(min_value=0.8, max_value=2.2, allow_nan=False, allow_infinity=False))
    kurt = draw(
        st.floats(
            min_value=3.0 + 1.5 * skew * skew + 0.1,
            max_value=3.0 + 1.5 * skew * skew + 2.5,
            allow_nan=False,
            allow_infinity=False,
        )
    )
    assume(classify_type(mean, var, skew, kurt) == PearsonType.VI)
    return mean, var, skew, kurt


@st.composite
def invalid_moments(draw):
    mean = draw(finite_mean)
    var = draw(positive_var)
    skew = draw(st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False))
    kurt = draw(
        st.floats(
            min_value=-1.0,
            max_value=skew**2 + 0.95,
            allow_nan=False,
            allow_infinity=False,
        )
    )
    assume(kurt < skew**2 + 1.0)
    return mean, var, skew, kurt


def _distribution_from_constructible(moments):
    mean, var, skew, kurt = moments
    try:
        return from_moments(mean, var, skew, kurt)
    except (MomentDomainError, ValueError, NotImplementedError) as exc:
        pytest.fail(f"constructible moments failed: {moments!r}: {type(exc).__name__}: {exc}")


class TestConstructibleMomentProperties:
    @given(constructible_moments())
    @settings(max_examples=60, deadline=5000)
    def test_valid_moments_construct_distribution_with_matching_kind(self, moments):
        expected_kind = classify_type(*moments)
        dist = _distribution_from_constructible(moments)

        assert getattr(dist, "kind", None) == expected_kind

    @given(constructible_moments())
    @settings(max_examples=60, deadline=5000)
    def test_pdf_cdf_and_quantiles_satisfy_distribution_invariants(self, moments):
        mean, var, _, _ = moments
        dist = _distribution_from_constructible(moments)
        lower, upper = dist.support()

        x = np.asarray(dist.ppf(np.array([0.1, 0.25, 0.5, 0.75, 0.9])), dtype=float)
        assume(np.all(np.isfinite(x)))
        pdf = np.asarray(dist.pdf(x), dtype=float)
        cdf = np.asarray(dist.cdf(x), dtype=float)

        assert np.all(x >= lower)
        assert np.all(x <= upper)
        assert np.all(np.isfinite(pdf))
        assert np.all(pdf >= 0.0)
        assert np.all(np.isfinite(cdf))
        assert np.all((0.0 <= cdf) & (cdf <= 1.0))
        assert np.all(np.diff(cdf) >= -1.0e-10)

        probe = np.array([mean - math.sqrt(var), mean, mean + math.sqrt(var)])
        probe_cdf = np.asarray(dist.cdf(probe), dtype=float)
        assert np.all(np.diff(probe_cdf) >= -1.0e-10)

    @given(constructible_moments())
    @settings(max_examples=50, deadline=5000)
    def test_mid_quantile_roundtrip_is_tight_for_constructible_domains(self, moments):
        dist = _distribution_from_constructible(moments)
        q = np.array([0.2, 0.5, 0.8])
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            x = np.asarray(dist.ppf(q), dtype=float)
        assume(np.all(np.isfinite(x)))
        for warning in captured:
            assert issubclass(warning.category, BetaQuantilePrecisionWarning)
            assert "probability_bracket=" in str(warning.message)
        if captured:
            # A precision warning requires a specific gap in the CDF.
            actual = dist.cdf(x)
            idx = abs(actual - q) > 1e-10
            assert np.any(idx)
            neighbor = np.nextafter(x[idx], np.where(actual[idx] < q[idx], np.inf, -np.inf))
            other = dist.cdf(neighbor)
            assert np.all((actual[idx] - q[idx]) * (other - q[idx]) <= 0)
            assert np.all(abs(actual[idx] - q[idx]) <= abs(other - q[idx]) + 2e-15)

        assert np.allclose(dist.cdf(x), q, atol=1.0e-6, rtol=1.0e-6)
        assert np.allclose(dist.sf(x) + dist.cdf(x), 1.0, atol=1.0e-10)


class TestInvalidMomentProperties:
    @given(invalid_moments())
    @settings(max_examples=40, deadline=2000)
    def test_invalid_moment_domain_is_rejected(self, moments):
        with pytest.raises(MomentDomainError):
            classify_type(*moments)

        with pytest.raises(MomentDomainError):
            from_moments(*moments)


class TestSupportSpecificProperties:
    @given(finite_mean, positive_var, st.floats(min_value=1.2, max_value=2.8, allow_nan=False))
    @settings(max_examples=40, deadline=4000)
    def test_finite_support_symmetric_regions_have_closed_bounds(self, mean, var, kurt):
        assume(abs(kurt - 1.8) > 1e-6)
        dist = _distribution_from_constructible((mean, var, 0.0, kurt))
        lower, upper = dist.support()

        assert np.isfinite(lower)
        assert np.isfinite(upper)
        assert lower < upper
        lower_cdf = float(dist.cdf(lower))
        upper_cdf = float(dist.cdf(upper))
        assert 0.0 <= lower_cdf <= 5.0e-3
        assert 1.0 - 5.0e-3 <= upper_cdf <= 1.0
        assert lower <= dist.ppf(0.5) <= upper

    @given(finite_mean, positive_var)
    @settings(max_examples=30, deadline=3000)
    def test_normal_limit_is_stable_under_location_and_scale(self, mean, var):
        dist = _distribution_from_constructible((mean, var, 0.0, 3.0))

        assert dist.stats(moments="mvsk") == pytest.approx((mean, var, 0.0, 0.0), abs=1e-10)
        assert dist.ppf(0.5) == pytest.approx(mean, abs=1e-10)
        assert dist.cdf(mean) == pytest.approx(0.5, abs=1e-10)
