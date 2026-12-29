"""Method-of-moments estimation and support checks."""

import math
import pickle
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

import pearson_py as pp
from pearson_py.api import fit
from pearson_py.exceptions import UnsupportedTypeError

pytestmark = pytest.mark.core


class TestFitting:
    """Test data fitting functionality."""

    def test_fit_normal_mm(self):
        """Test fitting Normal distribution using Method of Moments."""
        # Generate data from N(0, 1)
        data = np.random.default_rng(42).normal(loc=0, scale=1, size=1000)

        # Fit
        dist = fit(data, method="MM")

        # Check moments
        m, v, s, k = dist.stats(moments="mvsk")

        # Sample moments
        sample_mean = np.mean(data)
        sample_var = np.var(data, ddof=1)
        sample_skew = stats.skew(data)
        sample_kurt = stats.kurtosis(data, fisher=True)

        assert np.isclose(m, sample_mean, atol=1e-10)
        assert np.isclose(v, sample_var, atol=1e-10)
        assert np.isclose(s, sample_skew, atol=1e-10)
        assert np.isclose(k, sample_kurt, atol=1e-10)

    def test_fit_beta_mm(self):
        """Test fitting Beta (Type I) distribution using Method of Moments."""
        # Generate data from Beta(2, 5)
        # Skewness != 0, Kurtosis < 3 usually
        data = stats.beta.rvs(2, 5, size=5000, random_state=42)

        dist = fit(data, method="MM")

        m, v, s, k = dist.stats(moments="mvsk")

        sample_mean = np.mean(data)
        sample_var = np.var(data, ddof=1)
        sample_skew = stats.skew(data)
        sample_kurt = stats.kurtosis(data, fisher=True)

        assert np.isclose(m, sample_mean, atol=1e-5)
        assert np.isclose(v, sample_var, atol=1e-5)
        assert np.isclose(s, sample_skew, atol=1e-4)
        assert np.isclose(k, sample_kurt, atol=1e-3)

    def test_fit_gamma_mm(self):
        """Test fitting Gamma (Type III) distribution using Method of Moments."""
        # Generate data from Gamma(k=2, theta=1)
        data = stats.gamma.rvs(2, size=5000, random_state=42)

        dist = fit(data, method="MM")

        m, v, s, k = dist.stats(moments="mvsk")

        sample_mean = np.mean(data)
        sample_var = np.var(data, ddof=1)
        sample_skew = stats.skew(data)
        sample_kurt = stats.kurtosis(data, fisher=True)

        assert np.isclose(m, sample_mean, atol=1e-5)
        assert np.isclose(v, sample_var, atol=1e-5)
        assert np.isclose(s, sample_skew, atol=1e-4)
        assert np.isclose(k, sample_kurt, atol=1e-3)


@pytest.mark.parametrize("method", ["MLE", "LMOM"])
@pytest.mark.parametrize("data", [[0, 1], [1, 1, 1], [1, 2, 3], [], [np.nan, 2, 3]])
def test_unsupported_method_precedes_sample_and_moment_validation(method, data):
    for estimate in (fit, pp.fit_with_diagnostics):
        with pytest.raises(UnsupportedTypeError, match=method):
            estimate(data, method=method)


@pytest.mark.parametrize("convention,expected", [("sample", 1.0), ("empirical", 2 / 3)])
def test_variance_convention(convention, expected):
    result = pp.fit_with_diagnostics([1, 2, 3], convention=convention)
    law, d = result
    assert isinstance(result, pp.FitResult)
    assert isinstance(d, pp.FitDiagnostics)
    assert isinstance(law, pp.FrozenPearson)
    assert law is result.distribution and d is result.diagnostics
    assert d.method == "MM" and d.n == 3 and d.convention == convention
    assert d.variance_ddof == (1 if convention == "sample" else 0)
    assert d.kind == law.kind == pp.PearsonType.VIII
    assert d.sample_moments == pytest.approx((2, expected, 0, 1.5))
    np.testing.assert_allclose(d.fitted_moments, d.sample_moments, atol=1e-14, rtol=0)
    assert d.fitted_moments.kurtosis == law.stats("k") + 3
    assert d.sample_moments.variance == pytest.approx(expected)
    assert d.n_outside == 0 and d.bounds is None and not d.adopt_bounds
    assert law.stats("mvsk") == fit([1, 2, 3], convention=convention).stats("mvsk")
    assert fit([1, 2, 3]).var() == pytest.approx(1.0)
    assert pickle.loads(pickle.dumps(result)).diagnostics == d


def _exact_moments(data, ddof):
    x = [Fraction(float(v)) for v in data]
    n = len(x)
    mean = sum(x) / n
    v, m3, m4 = [sum((a - mean) ** j for a in x) / n for j in (2, 3, 4)]
    skew = math.copysign(math.sqrt(float(m3 * m3 / v**3)), -1 if m3 < 0 else 1)
    return float(mean), float(v * n / (n - ddof)), skew, float(m4 / v**2)


@pytest.mark.parametrize("convention,ddof", [("sample", 1), ("empirical", 0)])
@pytest.mark.parametrize(
    "data",
    [
        [1, 2, 4, 6, 9],
        [0, 2, 2, 3, 3, 3, 4, 15],
        1e15 + np.arange(5) / 4,
        1e15 + np.array([0, 0.125, 0.25, 0.75, 1.0]),
        np.array([-3, -1, 0, 2, 7]) * 1e100,
        np.array([-3, -1, 0, 2, 7]) * 1e-100,
    ],
)
def test_moments_against_exact_rational_sums(data, convention, ddof):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = pp.fit_with_diagnostics(data, convention=convention).diagnostics
    target = _exact_moments(data, ddof)
    assert d.sample_moments.mean == target[0]
    np.testing.assert_allclose(d.sample_moments[1:], target[1:], rtol=3e-14, atol=0)
    if target[2] == 0:
        assert d.kind == pp.PearsonType.VIII


@pytest.mark.parametrize("data", [[0, 1, 2], np.ones(3)])
def test_bad_estimator_and_options(data):
    for estimate in (fit, pp.fit_with_diagnostics):
        with pytest.raises(ValueError, match="Unknown fitting method"):
            estimate(data, method="mm")
        with pytest.raises(ValueError, match="convention"):
            estimate(data, convention="adjusted")


@pytest.mark.parametrize(
    "bad",
    [[1 + 1j, 2, 3], np.ma.array([1, 2, 3], mask=[0, 0, 1]), [1, 2, np.inf], [[1, 2], [3, 4]], []],
)
def test_invalid_samples_are_not_silently_modified(bad):
    for estimate in (fit, pp.fit_with_diagnostics):
        with pytest.raises(ValueError):
            estimate(bad)


@pytest.mark.parametrize("data", [[3, 3, 3], [0, 1], [3, 3, 3, 1]])
def test_degenerate_samples_are_rejected_without_warnings(data):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for estimate in (fit, pp.fit_with_diagnostics):
            with pytest.raises(pp.MomentDomainError):
                estimate(data)


@pytest.mark.parametrize("data", [[0, 1e250, 2e250], [0, 1e-250, 2e-250], [-1e308, 0, 1e308]])
def test_unrepresentable_variance_is_a_precision_failure(data):
    with pytest.raises(pp.PrecisionError, match="variance"):
        fit(data)


@pytest.mark.parametrize("sign", [1, -1])
def test_support_exclusions_are_counted_on_the_reported_law(sign):
    data = sign * np.random.default_rng(42).uniform(size=100)
    before = data.copy()
    law, d = pp.fit_with_diagnostics(data)
    assert d.kind is pp.PearsonType.I
    assert d.support == law.support() == fit(data).support()
    lo, hi = d.support
    assert d.n_below == np.count_nonzero(data < lo) == (0 if sign == 1 else 4)
    assert d.n_above == np.count_nonzero(data > hi) == (4 if sign == 1 else 0)
    assert d.n_outside == 4
    np.testing.assert_array_equal(data, before)
    np.testing.assert_allclose(d.residuals, 0, rtol=0, atol=2e-14)
    assert np.count_nonzero(law.pdf(data) == 0) == 4


def test_signed_boundary_margins_use_classifier_coordinates():
    d = pp.fit_with_diagnostics([1, 2, 3]).diagnostics
    assert d.boundary_margins == pytest.approx(
        dict(domain=0.5, symmetry=0, normal=-1.5, uniform=-0.3)
    )
    assert d.classification_tolerance == 1e-8
    d = pp.fit_with_diagnostics([1, 2, 4, 6, 9]).diagnostics
    _, _, s, k = _exact_moments([1, 2, 4, 6, 9], 1)
    kappa = s**2 * (k + 3) ** 2 / (4 * (4 * k - 3 * s**2) * (2 * k - 3 * s**2 - 6))
    assert d.boundary_margins == pytest.approx(
        dict(domain=k - 1 - s * s, symmetry=s, gamma=2 * k - 3 * s * s - 6, inverse_gamma=kappa - 1)
    )
    assert d.boundary_margins["gamma"] < 0


def test_type_i_support_verification_cannot_shift_mean():
    target = (0.0, 1.0, 1.0, 3.0)
    baseline = pp.from_moments(*target)
    bounds = tuple(x + 9e-5 for x in baseline.support())
    checked = pp.from_moments(*target, bounds=bounds)
    assert checked.stats("mvsk") == baseline.stats("mvsk")
    assert checked.support() == baseline.support()
    assert checked.pdf(0) == baseline.pdf(0)
    moved = pp.from_moments(*target, bounds=bounds, adopt_bounds=True)
    assert moved.support() == bounds
    assert moved.mean() == pytest.approx(9e-5, abs=1e-15)


def test_adoption_reports_changes_relative_to_original_targets():
    data = np.random.default_rng(42).uniform(size=100)
    base = pp.fit_with_diagnostics(data).diagnostics
    lo, hi = base.support
    bounds = lo + 1e-5, hi + 2e-5
    checked = pp.fit_with_diagnostics(data, bounds=bounds).diagnostics
    assert checked.support == base.support and checked.bounds == bounds
    assert not checked.adopt_bounds
    assert checked.fitted_moments == base.fitted_moments
    law, d = pp.fit_with_diagnostics(data, bounds=bounds, adopt_bounds=True)
    assert d.support == law.support() == fit(data, bounds=bounds, adopt_bounds=True).support()
    np.testing.assert_allclose(d.support, bounds, rtol=0, atol=1e-15)
    assert d.adopt_bounds and d.bounds == bounds
    assert d.sample_moments == base.sample_moments
    factor = (bounds[1] - bounds[0]) / (hi - lo)
    assert d.residuals.mean == pytest.approx(
        bounds[0] + (base.sample_moments.mean - lo) * factor - base.sample_moments.mean, abs=1e-15
    )
    assert d.residuals.variance == pytest.approx(
        base.sample_moments.variance * (factor**2 - 1), abs=1e-15
    )
    np.testing.assert_allclose(
        d.residuals, np.subtract(d.fitted_moments, d.sample_moments), rtol=0, atol=0
    )


@pytest.mark.parametrize("adopt", [True, False])
def test_support_mismatch_is_always_rejected(adopt):
    with pytest.raises(pp.MomentDomainError, match="inconsistent"):
        pp.fit_with_diagnostics([1, 2, 4, 6, 9], bounds=(0, 10), adopt_bounds=adopt)


def test_adoption_requires_explicit_type_i_bounds():
    with pytest.raises(ValueError, match="bounds"):
        fit([1, 2, 4, 6, 9], adopt_bounds=True)
    with pytest.raises(ValueError, match="Type I"):
        pp.from_moments(0, 1, 0, 3, bounds=(-math.inf, math.inf), adopt_bounds=True)
    with pytest.raises(ValueError, match="adopt_bounds"):
        pp.from_moments(0, 1, 1, 3, bounds=(-1, 3), adopt_bounds="false")


@pytest.mark.parametrize("sign", [1, -1])
def test_gamma_boundary_and_reflection_diagnostics(sign):
    # These frequencies yield central moments 1/2, 1/2 and 3/2.
    data = sign * np.repeat([0, 1, 3], [2, 9, 1])
    law, d = pp.fit_with_diagnostics(data, convention="empirical")
    assert law.kind == d.kind == pp.PearsonType.III
    assert d.sample_moments == pytest.approx([sign, 0.5, sign * math.sqrt(2), 6])
    assert d.boundary_margins["gamma"] == pytest.approx(0, abs=2e-15)
    assert "inverse_gamma" not in d.boundary_margins
    assert math.isinf(d.support[1 if sign > 0 else 0])
    np.testing.assert_allclose(d.residuals, 0, rtol=0, atol=4e-15)


@pytest.mark.parametrize("sign", [1, -1])
def test_observations_at_finite_endpoints_remain_in_support(sign):
    # Exact empirical raw moments 1, 2, 6, 24 before reflection.
    data = sign * np.repeat([0, 1, 2, 4, 6], [35, 64, 15, 5, 1])
    law, d = pp.fit_with_diagnostics(data, convention="empirical")
    assert d.kind == law.kind == pp.PearsonType.X
    assert d.support == ((0, math.inf) if sign > 0 else (-math.inf, 0))
    assert d.n_outside == 0
    assert d.boundary_margins["exponential_skew_squared"] == 0
    assert d.boundary_margins["exponential_kurtosis"] == 0


@pytest.mark.parametrize("data", [[0, 1e-12, 1], [0, 1 - 1e-12, 1]])
def test_near_two_point_sample_cannot_gain_a_spurious_gap_from_rounding(data):
    with pytest.raises(pp.PrecisionError, match="two-point"):
        pp.fit_with_diagnostics(data)


def test_integer_conversion_must_preserve_input_values():
    with pytest.raises(pp.PrecisionError, match="Integer"):
        fit(np.arange(2**54, 2**54 + 5, dtype=np.int64))


@pytest.mark.parametrize(
    "x",
    [
        [-1, 0, 1],
        [-1, 0, 0, 0, 1],
        [-1, 0, 0, 0, 0, 0, 1],
        [-1, 0, 0.5, 1],
    ],
)
def test_finite_variance_near_top_of_float64_range(x):
    data = np.array(x) * 1e154
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        law, d = pp.fit_with_diagnostics(data)
    np.testing.assert_allclose(law.var(), _exact_moments(data, 1)[1], rtol=5e-14, atol=0)
    assert np.isfinite(d.fitted_moments).all()
