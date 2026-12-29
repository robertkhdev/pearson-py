"""Regression tests for Type IV overflow, direct tails, and normalized densities.

References are computed at runtime from independently authored Python shape
parameters, a complex-gamma density, and 70-digit mpmath integration.
"""

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import t

from pearson_py import from_moments
from pearson_py.tests.public_reference_cases import AnalyticTypeIV
from pearson_py.types.type4_general import Type4Spec

pytestmark = [pytest.mark.numerical, pytest.mark.reference]


@pytest.mark.parametrize("nu", [-0.625, 0.625])
def test_density_at_affine_location_matches_gamma_normalizer(nu):
    """The location density is recomputed by an independent Python formula."""
    reference = AnalyticTypeIV(4.375, nu, 0.4375, 1.375)
    law = Type4Spec(m=reference.m, nu=nu, loc=reference.loc, scale=reference.scale)
    assert law.pdf(reference.loc) == pytest.approx(reference.pdf(reference.loc), abs=2e-13)


@pytest.mark.parametrize("m,nu", [(3.625, 19.875), (8.375, 729.625)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_high_precision_reference_values(m, nu, sign):
    """Authored shape cases exercise moderate and overflowing asymmetry."""
    reference = AnalyticTypeIV(m, sign * nu, -0.875, 0.625)
    law = from_moments(*reference.moments)
    mean, variance, _, _ = reference.moments
    x = mean + np.sqrt(variance) * np.array([-1.0, 0.0, 2.0])
    expected_pdf = reference.pdf(x)
    np.testing.assert_allclose(law.cdf(x), reference.cdf(x), atol=2e-11, rtol=0)
    np.testing.assert_allclose(law.pdf(x), expected_pdf, atol=2e-11, rtol=2e-10)
    np.testing.assert_allclose(law.logpdf(x), np.log(expected_pdf), atol=2e-10, rtol=0)


@pytest.mark.parametrize("m,nu", [(3.625, 19.875), (7.875, 79.625), (8.375, 729.625)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_public_quantiles_ordered_and_invertible(m, nu, sign):
    """Exercise the public adapter for independently authored shapes."""
    reference = AnalyticTypeIV(m, sign * nu, -0.875, 0.625)
    law = from_moments(*reference.moments)
    probabilities = np.array([[0.01, 0.05, 0.1], [0.5, 0.9, 0.99]])
    values = law.ppf(probabilities)
    assert values.shape == probabilities.shape
    assert np.all(np.isfinite(values))
    assert np.all(np.diff(values.ravel()) > 0)
    np.testing.assert_allclose(law.cdf(values), probabilities, atol=2e-11, rtol=0)
    np.testing.assert_allclose(law.sf(values), 1 - probabilities, atol=2e-11, rtol=0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_four_physical_moments_at_overflow_case(sign):
    """Physical quadrature checks moments from an independent recurrence."""
    reference = AnalyticTypeIV(8.375, sign * 729.625, -0.875, 0.625)
    mean, variance, skew, kurt = reference.moments
    law = from_moments(*reference.moments)
    measured = []
    scale = math.sqrt(variance)
    for order in range(5):
        value = sum(
            quad(
                lambda z, order=order: z**order * law.pdf(mean + scale * z) * scale,
                lower,
                upper,
                epsabs=2e-10,
                epsrel=2e-10,
                limit=300,
            )[0]
            for lower, upper in [(-np.inf, -2), (-2, 0), (0, 2), (2, np.inf)]
        )
        measured.append(value)
    np.testing.assert_allclose(measured, [1, 0, 1, skew, kurt], atol=2e-9, rtol=0)


@pytest.mark.parametrize(
    "m,nu", [(0.55, -2), (0.8, 2), (1.0, -10), (1.2, 5), (2.5, -1000), (9.125, 733.25)]
)
def test_proper_laws_without_four_finite_moments(m, nu):
    """The numerical fix applies to all proper Type IV shapes, not only the study."""
    law = Type4Spec(m=m, nu=nu)
    probabilities = np.array([0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999])
    values = law.ppf_vec(probabilities)
    assert np.all(np.isfinite(values))
    assert np.all(np.diff(values) > 0)
    np.testing.assert_allclose(law.cdf_vec(values), probabilities, atol=2e-11, rtol=0)


@pytest.mark.parametrize("nu", [-733.25, 2.0, 1027.25])
def test_direct_survival_and_inverse_extreme_tail(nu):
    """Direct SF/ISF preserve a small tail instead of subtracting it from one."""
    law = Type4Spec(m=4.0, nu=nu, loc=2, scale=1.7)
    for probability in [1e-12, 1e-8, 0.01, 0.5]:
        x = law.isf(probability)
        assert math.isfinite(x)
        np.testing.assert_allclose(law.sf(x), probability, rtol=2e-9, atol=1e-16)
    assert law.isf(0) == math.inf
    assert law.isf(1) == -math.inf


@pytest.mark.parametrize("m", [0.51, 0.8, 1.0, 4.0, 50.0])
def test_symmetric_law_matches_student_density_and_quantiles(m):
    """The entire symmetric Type IV family has an independent Student-t oracle."""
    law = Type4Spec(m=m, nu=0, loc=1, scale=1.5)
    degrees = 2 * m - 1
    reference = t(degrees, loc=1, scale=1.5 / np.sqrt(degrees))
    probabilities = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    np.testing.assert_allclose(
        law.ppf_vec(probabilities), reference.ppf(probabilities), atol=2e-10, rtol=2e-10
    )
    np.testing.assert_allclose(
        law.pdf_vec(np.array([-2, 0, 1, 3, 5])),
        reference.pdf([-2, 0, 1, 3, 5]),
        atol=2e-12,
        rtol=2e-12,
    )


def test_quadrature_inverse_fallback_remains_the_same_law(monkeypatch):
    """An unavailable interpolation proposal must not switch to a Gaussian CDF."""
    law = Type4Spec(m=4.1, nu=-3.125)
    monkeypatch.setattr(law._shape, "_prepare_solution", lambda: None)
    probabilities = np.array([0.05, 0.5, 0.95])
    np.testing.assert_allclose(
        law.cdf_vec(law.ppf_vec(probabilities)), probabilities, atol=2e-11, rtol=0
    )


def test_affine_reflection_and_log_density_range():
    """Preserve affine/reflection symmetry and finite log densities in far tails."""
    positive = Type4Spec(m=3.5, nu=-733.25)
    negative = Type4Spec(m=3.5, nu=733.25)
    affine = Type4Spec(m=3.5, nu=-733.25, loc=2, scale=1.7)
    probabilities = np.array([0.01, 0.1, 0.5, 0.9, 0.99])
    quantiles = positive.ppf_vec(probabilities)
    np.testing.assert_allclose(
        affine.ppf_vec(probabilities), 2 + 1.7 * quantiles, atol=2e-10, rtol=2e-12
    )
    np.testing.assert_allclose(
        negative.ppf_vec(1 - probabilities), -quantiles, atol=2e-10, rtol=2e-12
    )
    assert np.isfinite(positive.logpdf(1e200))
    assert np.isfinite(positive.logpdf(-1e200))
    assert np.isnan(positive.pdf(np.nan))
    assert np.isnan(positive.cdf(np.nan))
    assert np.isnan(positive.ppf(np.nan))
    assert positive.pdf(-np.inf) == 0
    assert positive.pdf(np.inf) == 0


@pytest.mark.parametrize("parameter", ["m", "nu", "loc", "scale"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_parameters_rejected(parameter, value):
    """Reject nonfinite inputs before constructing any numerical normalization."""
    arguments = dict(m=4.0, nu=1.0, loc=0.0, scale=1.0)
    arguments[parameter] = value
    with pytest.raises(ValueError, match="finite"):
        Type4Spec(**arguments)


@pytest.mark.parametrize("m", [1e8, 1e16, 1e100])
def test_large_symmetric_shape_retains_quadratic_mode(m):
    """A narrow mode must not disappear in a subtraction of log-cosh values."""
    law = Type4Spec(m=m, nu=0)
    degrees = 2 * m - 1
    reference = t(degrees, scale=1 / math.sqrt(degrees))
    points = np.array([-2, -0.5, 0, 0.5, 2]) / math.sqrt(degrees)
    np.testing.assert_allclose(law.pdf_vec(points), reference.pdf(points), rtol=2e-12)
    np.testing.assert_allclose(law.cdf_vec(points), reference.cdf(points), atol=2e-12, rtol=0)
    probabilities = np.array([0.1, 0.5, 0.9])
    np.testing.assert_allclose(
        law.ppf_vec(probabilities),
        reference.ppf(probabilities),
        atol=2e-12 / math.sqrt(degrees),
        rtol=2e-10,
    )


def test_concentrated_asymmetric_density_matches_complex_gamma():
    """Independent high-precision normalization checks cancellation at a nonzero mode."""
    import mpmath as mp

    m, nu, point = 1e16, 1e16, -0.5
    with mp.workdps(100):
        shape, asymmetry, z = mp.mpf(m), mp.mpf(nu), mp.mpf(point)
        log_normalizer = (
            (2 * shape - 2) * mp.log(2)
            + 2 * mp.re(mp.loggamma(shape + 0.5j * asymmetry))
            - mp.log(mp.pi)
            - mp.loggamma(2 * shape - 1)
        )
        expected = float(mp.exp(log_normalizer - shape * mp.log1p(z * z) - asymmetry * mp.atan(z)))
    assert Type4Spec(m=m, nu=nu).pdf(point) == pytest.approx(expected, rel=2e-12)


@pytest.mark.parametrize("orientation", [-1, 1])
def test_finite_affine_difference_and_quantile_survive_intermediate_overflow(orientation):
    """A standardized distance of two remains two when physical subtraction overflows."""
    law = Type4Spec(m=4, nu=0, loc=-orientation * 1e308, scale=1e308)
    point = orientation * 1e308
    expected = float(t.cdf(orientation * 2 * math.sqrt(7), df=7))
    assert law.cdf(point) == pytest.approx(expected, abs=2e-13)
    assert law.ppf(expected) == pytest.approx(point, rel=2e-12)


def test_extreme_nu_small_scale_has_finite_moments_and_inverse_gamma_limit():
    """Large squared shapes cancel in ratios; their physical moments remain finite."""
    from scipy.stats import invgamma

    law = Type4Spec(m=4, nu=1e200, scale=1e-200)
    np.testing.assert_allclose(
        [law.mean(), law.var(), law.skew(), law.kurt()],
        [-1 / 6, 1 / 180, -math.sqrt(5), 15],
        rtol=2e-14,
    )
    for point in [-0.1, -0.2, -0.4]:
        assert law.pdf(point) == pytest.approx(invgamma.pdf(-point, 7), rel=2e-11)
        assert law.cdf(point) == pytest.approx(invgamma.sf(-point, 7), abs=2e-12)


@pytest.mark.parametrize("m,nu", [(1e308, 0), (1e100, 1e100)])
def test_unresolvable_coordinate_shapes_rejected(m, nu):
    """A finite parameter is not accepted when float64 cannot represent the numerical shape."""
    with pytest.raises(ValueError, match="float64"):
        Type4Spec(m=m, nu=nu)


@pytest.mark.parametrize("value,error", [(float("nan"), 0), (1.0, 0.1)])
def test_unreliable_normalization_quadrature_rejected(monkeypatch, value, error):
    """Failure diagnostics are checked instead of discarding QUADPACK error estimates."""
    import pearson_py.types.type4_general as module

    monkeypatch.setattr(module, "quad", lambda *args, **kwargs: (value, error, {}, "failed"))
    with pytest.raises(RuntimeError, match="quadrature failed"):
        module._Type4Shape(4.125, 0.37)


@pytest.mark.parametrize("nu", [0, 2, 733.25])
def test_log_tails_survive_probability_underflow(nu):
    """Far-tail log probabilities match the independently normalized power-law limit."""
    import mpmath as mp

    law = Type4Spec(m=4, nu=nu)
    with mp.workdps(80):
        m, asymmetry = mp.mpf(4), mp.mpf(nu)
        log_normalizer = (
            (2 * m - 2) * mp.log(2)
            + 2 * mp.re(mp.loggamma(m + 0.5j * asymmetry))
            - mp.log(mp.pi)
            - mp.loggamma(2 * m - 1)
        )
        shared = log_normalizer - mp.log(2 * m - 1) + (1 - 2 * m) * mp.log(mp.mpf("1e200"))
        lower = float(shared + asymmetry * mp.pi / 2)
        upper = float(shared - asymmetry * mp.pi / 2)
    assert law.cdf(-1e200) == 0
    assert law.sf(1e200) == 0
    assert law.logcdf(-1e200) == pytest.approx(lower, abs=2e-10)
    assert law.logsf(1e200) == pytest.approx(upper, abs=2e-10)


def test_log_complement_preserves_a_representable_small_departure_from_one():
    """The log of a near-one CDF does not round to zero with the CDF itself."""
    law = Type4Spec(m=4, nu=733.25)
    survival = law.sf(-2)
    assert survival > 0
    assert law.cdf(-2) == 1
    assert law.logcdf(-2) == pytest.approx(math.log1p(-survival), rel=2e-12, abs=0)
    assert law.logcdf(np.inf) == 0
    assert law.logcdf(-np.inf) == -np.inf
    assert law.logsf(np.inf) == -np.inf
    assert law.logsf(-np.inf) == 0


@pytest.mark.parametrize("order", [2, 3, 4, 5, 6])
def test_physical_raw_moment_recurrence_matches_shifted_student(order):
    """A shifted symmetric law checks all binomial terms through order six."""
    law = Type4Spec(m=5, nu=0, loc=0.75, scale=1.2)
    # Analytic Student-t even moments; scipy.t.moment above order four uses
    # generic quadrature and is not a sufficiently accurate oracle here.
    central = [
        1,
        0,
        0.4**2 * 9 / 7,
        0,
        0.4**4 * 3 * 9**2 / (7 * 5),
        0,
        0.4**6 * 15 * 9**3 / (7 * 5 * 3),
    ]
    expected = sum(math.comb(order, k) * 0.75 ** (order - k) * central[k] for k in range(order + 1))
    assert law.moment(order) == pytest.approx(expected, rel=2e-12)


def test_physical_second_moment_does_not_require_four_finite_moments():
    """A finite physical second moment survives standardized overflow and divergent kurtosis."""
    law = Type4Spec(m=2, nu=1e200, scale=1e-200)
    assert law.moment(2) == pytest.approx(0.5, rel=2e-14)
    assert math.isnan(law.moment(3))
    assert law.moment(4) == math.inf


def test_physical_second_moment_does_not_evaluate_an_overflowing_fourth_moment():
    law = Type4Spec(m=4, nu=0, scale=1e150)
    assert law.moment(2) == pytest.approx(2e299, rel=2e-14)
    assert law.moment(3) == 0
    assert law.moment(4) == math.inf
    assert law.moment(0) == 1


@pytest.mark.parametrize("order", [-1, 0.5])
def test_raw_moment_order_rejected(order):
    with pytest.raises(ValueError, match="nonnegative integer"):
        Type4Spec(m=4).moment(order)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("failure", ["arithmetic", "nonfinite", "unsuccessful", "no_interpolant"])
def test_dense_solver_failure_retries_with_quadrature(monkeypatch, failure):
    from types import SimpleNamespace

    from pearson_py.types import type4_general

    calls = []

    def bad_solver(*args, **kwargs):
        calls.append(1)
        if failure == "arithmetic":
            np.divide(0.0, 0.0)
            pytest.fail("The proposal solver must trap invalid arithmetic")
        return SimpleNamespace(
            success=failure != "unsuccessful",
            sol=None if failure == "no_interpolant" else pytest.fail,
            y=np.array([[0.0, np.nan if failure == "nonfinite" else 0.5, 1.0]]),
        )

    monkeypatch.setattr(type4_general, "solve_ivp", bad_solver)
    # Isolate the failed proposal from any cached shapes used by other tests.
    monkeypatch.setattr(type4_general, "_shape_data", type4_general._Type4Shape)
    law = Type4Spec(m=4.25, nu=-2.75)
    for q in [0.01, 0.25, 0.75, 0.99]:
        assert law.cdf(law.ppf(q)) == pytest.approx(q, abs=2e-12, rel=0)
        assert law.sf(law.isf(q)) == pytest.approx(q, abs=2e-12, rel=0)
    assert len(calls) == 1


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_skewed_type_iv_inversion_without_invalid_arithmetic():
    law = from_moments(0, 1, math.sqrt(3.5), 10.8)
    levels = np.array([0.0025, 0.01, 0.25, 0.5, 0.75, 0.99, 0.9975])
    x = law.ppf(levels)
    assert np.all(np.diff(x) > 0)
    np.testing.assert_allclose(law.cdf(x), levels, atol=2e-12, rtol=0)
    np.testing.assert_allclose(law.sf(law.isf(levels)), levels, atol=2e-12, rtol=0)
