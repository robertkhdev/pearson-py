"""Independent checks at support, moment, fitting and probability limits."""

import math
import pickle

import mpmath as mp
import numpy as np
import pytest
from scipy import stats

import pearson_py as pp
from pearson_py import PearsonType as P

pytestmark = [pytest.mark.numerical, pytest.mark.reference]


@pytest.mark.parametrize("variance", [1e-6, 1.0, 2.0, 100.0, 1e6])
@pytest.mark.parametrize("sign", [-1, 1])
def test_exact_sixth_moment_cutoff(variance, sign):
    law = pp.from_moments(0, variance, sign * 3, 26.25)
    assert law.kind == P.VI and law.moment_existence_limit(strict=True) == 6
    assert law.moment_exists(5) and not law.moment_exists(6)
    assert law.moment(6, strict=True) == math.inf


@pytest.mark.parametrize("scale", [2.0**-12, 1.0, 2.0**12])
@pytest.mark.parametrize("upper", [0.0, 2.0**-60, -(2.0**-60)])
def test_reflected_gamma_at_upper_endpoint(scale, upper):
    mean = upper - scale / 4
    # Use the endpoint of the actual input tuple after rounding the mean.
    endpoint = mean + scale / 4
    law = pp.from_moments(mean, scale**2, -8, 99)
    assert law.support() == (-math.inf, endpoint)
    x = endpoint - scale * np.array([1e-18, 1e-17, 1e-14, 1e-10, 1.0])
    z = (endpoint - x) / (4 * scale)
    with mp.workdps(60):
        mass = np.array([float(mp.gammainc(1 / 16, 0, float(t), regularized=True)) for t in z])
        density = [
            float(mp.power(float(t), -15 / 16) * mp.exp(-float(t)) / (4 * scale * mp.gamma(1 / 16)))
            for t in z
        ]
    for actual, expected in [
        (law.sf(x), mass),
        (law.cdf(x), 1 - mass),
        (law.logsf(x), np.log(mass)),
        (law.logcdf(x), np.log1p(-mass)),
        (law.pdf(x), density),
        (law.logpdf(x), np.log(density)),
    ]:
        np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=0)
    np.testing.assert_allclose(law.isf(mass), x, rtol=3e-13, atol=0)
    np.testing.assert_allclose(law.ppf(1 - mass), x, rtol=3e-13, atol=0)
    assert law.sf(endpoint) == 0 and law.pdf(endpoint) == math.inf
    assert law.pdf(np.nextafter(endpoint, math.inf)) == 0


def test_reflected_draws_keep_small_distances_and_rng_state():
    law = pp.from_moments(-0.25, 1, -8, 99)
    law.random_state = 42
    replay = pickle.loads(pickle.dumps(law))
    expected = -stats.gamma.rvs(1 / 16, scale=4, size=100_000, random_state=42)
    actual = law.rvs(size=100_000)
    assert np.all(actual < 0)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(replay.rvs(size=(100, 1000)).ravel(), actual)
    assert law.sf(-1e-18) == pytest.approx(0.07106967629455638, rel=2e-14)


@pytest.mark.parametrize("kurt", [1e12, 1e16, 1e17, 1e100, np.finfo(float).max])
def test_unresolved_student_kurtosis_is_rejected(kurt):
    with pytest.raises(pp.PrecisionError, match="kurtosis"):
        pp.from_moments(0, 1, 0, kurt)


def test_resolved_student_next_to_four_and_explicit_boundary():
    nu = math.nextafter(4, 5)
    kurt = 3 + 6 / (nu - 4)
    law = pp.from_moments(0, 1, 0, kurt)
    assert law.moment_exists(4) and not law.moment_exists(5)
    assert law.moment(4) == pytest.approx(kurt, rel=2e-15)
    assert law.stats("k") == kurt - 3
    assert not pp.get_dist(P.VII, nu=4).moment_exists(4)


@pytest.mark.parametrize("x,width", [([7, 11], 12), ([1, 3], 6), ([1, 2, 4], 6), ([2, 5, 8], 12)])
@pytest.mark.parametrize("offset", [-1024, 0, 2**40])
def test_uniform_l_scale_is_decided_in_physical_units(x, width, offset):
    data = np.array(x) + offset
    bounds = (offset, offset + width)
    law, info = pp.fit_with_diagnostics(data, "LMOM", family=P.VIII, bounds=bounds)
    assert info.boundary and info.parameters["m"] == 1
    assert law.support() == bounds
    with pytest.raises(pp.MomentDomainError):
        pp.fit(data, "LMOM", family=P.II, bounds=bounds)


@pytest.mark.parametrize("direction,family,other", [(1, P.VIII, P.II), (-1, P.II, P.VIII)])
def test_uniform_neighbor_is_never_snapped_to_the_boundary(direction, family, other):
    bounds = (0, 12)
    x = [7, math.nextafter(11, 11 + direction)]
    with pytest.raises(pp.MomentDomainError):
        pp.fit(x, "LMOM", family=other, bounds=bounds)
    with pytest.raises(pp.PrecisionError):
        pp.fit(x, "LMOM", family=family, bounds=bounds)
    _, info = pp.fit_with_diagnostics(
        [7, 11 + direction * 1e-6], "LMOM", family=family, bounds=bounds
    )
    assert not info.boundary and info.parameters["m"] > 0


@pytest.mark.parametrize("offset", [2**53, 2**54, 2**56])
def test_exponential_lmom_uses_unrounded_mean(offset):
    step = math.ulp(float(offset))
    law, info = pp.fit_with_diagnostics([offset, offset + step], "LMOM", family=P.X)
    assert info.parameters["loc"] == offset - step / 2 and info.parameters["theta"] == step
    assert law.support()[0] == offset - step / 2
    with pytest.raises(pp.PrecisionError):
        pp.fit([offset, offset + step], "LMOM", family=P.NORMAL)
    with pytest.raises(pp.PrecisionError):
        pp.fit([offset + step, offset + 2 * step], "LMOM", family=P.X)


@pytest.mark.parametrize("shape", [0.125, 1, 2, 3.75, 100, 10000])
def test_gamma_logarithms_beyond_underflow(shape):
    law = pp.get_dist(P.III, k=shape, theta=2)
    x = np.array([2e-280, 2e-200, 2.0, 2e3, 4e4])
    with mp.workdps(65):
        left = [float(mp.log(mp.gammainc(shape, 0, float(t) / 2, regularized=True))) for t in x]
        right = [
            float(mp.log(mp.gammainc(shape, float(t) / 2, mp.inf, regularized=True))) for t in x
        ]
    np.testing.assert_allclose(law.logcdf(x), left, rtol=2e-13, atol=2e-11)
    np.testing.assert_allclose(law.logsf(x), right, rtol=2e-13, atol=2e-11)
    assert law.logsf(x[-1]) == pytest.approx(right[-1], rel=2e-13)
    assert law.logsf(math.inf) == law.logcdf(0) == -math.inf


@pytest.mark.parametrize("a,b", [(1, 5), (2.5, 8), (10, 4.25)])
def test_beta_prime_logarithms_beyond_underflow(a, b):
    law = pp.get_dist(P.VI, m=a, n=b, theta=2)
    x = np.array([1e100, 1e200, 1e300])
    with mp.workdps(60):
        expected = [
            float(mp.log(mp.betainc(b, a, 0, 2 / (mp.mpf(float(t)) + 2), regularized=True)))
            for t in x
        ]
    np.testing.assert_allclose(law.logsf(x), expected, rtol=2e-13)
    inverse = pp.get_dist(P.VI, m=b, n=a, theta=0.5)
    np.testing.assert_allclose(inverse.logcdf(1 / x), expected, rtol=2e-13)
    assert law.logsf(x[-1]) == pytest.approx(expected[-1], rel=2e-13)


def test_log_tails_use_physical_distance_even_when_standardization_underflows():
    for law in (pp.get_dist(P.III, k=2, theta=1e200), pp.get_dist(P.VI, m=2, n=1, theta=1e200)):
        target = -800 * math.log(10) - (math.log(2) if law.kind == P.III else 0)
        assert law.logcdf(1e-200) == pytest.approx(target, abs=1e-11)
    assert pp.from_moments(-2, 1, -1, 4.5).logcdf(-500) == pytest.approx(
        -1000 + math.log(1 + 1000 + 1000**2 / 2 + 1000**3 / 6), abs=1e-11
    )
    np.testing.assert_allclose(
        pp.TypeIII.logsf([1000, 1000], [1, 2]), [-1000, -1000 + math.log(1001)]
    )
    law = pp.get_dist(P.VI, m=1, n=5, theta=1e-200)
    assert law.logsf(1e200) == pytest.approx(-2000 * math.log(10), abs=1e-11)


@pytest.mark.parametrize("a,b", [(1e9, 1e9), (1e14, 2e14), (1e18, 1e18), (2e18, 1e18)])
def test_concentrated_beta_against_integrated_density(a, b):
    law = pp.get_dist(P.I, a=a, b=b)
    points = a / (a + b) + np.array([-4.0, -0.5, 0.0, 0.5, 4.0]) * math.sqrt(a * b / (a + b) ** 3)
    with mp.workdps(70):
        alpha, beta = mp.mpf(a), mp.mpf(b)
        center = alpha / (alpha + beta)
        scale = mp.sqrt(center * (1 - center) / (alpha + beta + 1))
        normalizer = mp.loggamma(alpha + beta) - mp.loggamma(alpha) - mp.loggamma(beta)

        def density(z):
            t = center + scale * z
            return scale * mp.exp(normalizer + (alpha - 1) * mp.log(t) + (beta - 1) * mp.log1p(-t))

        expected = [
            float(mp.quad(density, [-15, (mp.mpf(float(x)) - center) / scale])) for x in points
        ]
        expected_density = [
            float(density((mp.mpf(float(x)) - center) / scale) / scale) for x in points
        ]
    np.testing.assert_allclose(law.pdf(points), expected_density, rtol=2e-12, atol=0)
    lower, upper = law.cdf(points), law.sf(points)
    assert np.all(np.diff(lower) > 0) and np.all(np.diff(upper) < 0)
    np.testing.assert_allclose(lower, expected, rtol=2e-12, atol=1e-15)
    np.testing.assert_allclose(lower + upper, 1, rtol=0, atol=2e-15)
    np.testing.assert_allclose(law.logcdf(points), np.log(lower), atol=2e-13)
    np.testing.assert_allclose(law.logsf(points), np.log(upper), atol=2e-13)
    assert law.cdf(points[2]) == lower[2] and law.sf(points[2]) == upper[2]


def test_concentrated_beta_symmetry_quantiles_and_mixed_shapes():
    law = pp.get_dist(P.I, a=1e18, b=1e18)
    assert law.cdf(0.5) == law.sf(0.5) == law.ppf(0.5) == law.isf(0.5) == 0.5
    assert law.cdf_extended(law.ppf_extended(0.5)) == 0.5
    np.testing.assert_array_equal(pp.TypeI.cdf(0.5, [2, 1e18], [2, 1e18]), [0.5, 0.5])
    symmetric = pp.get_dist(P.II, m=1e18, a=1)
    q = np.array([0.01, 0.25, 0.5, 0.75, 0.99])
    np.testing.assert_allclose(symmetric.cdf(symmetric.ppf(q)), q, atol=2e-10, rtol=0)
    np.testing.assert_allclose(symmetric.sf(symmetric.isf(q)), q, atol=2e-10, rtol=0)
    assert math.isfinite(law.logcdf(0.25)) and law.logcdf(0.25) == law.logsf(0.75)


@pytest.mark.parametrize("shape", [1.001, 1.0125, 1.25, 2.1])
def test_gamma_lower_limit_at_small_noninteger_shape(shape):
    x = 1e-307
    # Relative difference between the leading series term and P is below x.
    target = shape * math.log(x) - math.lgamma(shape + 1)
    assert pp.get_dist(P.III, k=shape).logcdf(x) == pytest.approx(target, abs=2e-12)


def test_positive_mass_one_float_inside_reflected_support():
    law = pp.from_moments(-0.25, 1, -8, 99)
    gap = math.ulp(0.0)
    with mp.workdps(60):
        expected = float(mp.gammainc(1 / 16, 0, mp.mpf(gap) / 4, regularized=True))
    assert law.sf(-gap) == pytest.approx(expected, abs=0, rel=1e-13)
    assert law.logcdf(-gap) == pytest.approx(-expected, abs=0, rel=1e-13)
    assert math.isfinite(law.pdf(-gap))
    assert law.logsf(-gap) == pytest.approx(math.log(expected), abs=1e-12)
    assert pp.get_dist(P.III, k=1 / 16, theta=4).cdf(gap) == law.sf(-gap)


@pytest.mark.parametrize("a,b", [(1e4, 5), (1e6, 1e6), (1e9, 1e9)])
def test_beta_prime_log_tail_with_large_powers(a, b):
    law = pp.get_dist(P.VI, m=a, n=b)
    x = 1e-200
    # I_{x/(1+x)}(a,b) has relative correction O((a+b)*x).
    with mp.workdps(60):
        expected = float(a * mp.log(x) - mp.log(a * mp.beta(a, b)))
    assert law.logcdf(x) == pytest.approx(expected, rel=1e-14)
    assert pp.get_dist(P.VI, m=b, n=a).logsf(1 / x) == pytest.approx(expected, rel=1e-14)


def test_fixed_exponential_does_not_accept_rounded_location_residual():
    offset = 2**53
    with pytest.raises(pp.PrecisionError, match="residual"):
        pp.fit([offset, offset + 2], "LMOM", family=P.X, bounds=(0, math.inf))
    _, info = pp.fit_with_diagnostics(
        [offset, offset + 2], "LMOM", family=P.X, bounds=(offset, math.inf)
    )
    assert info.parameters["theta"] == 1


@pytest.mark.parametrize("center,half_width", [(0.1, 1.0), (1.0, 0.1), (1e6, 0.1)])
def test_concentrated_beta_uses_original_center(center, half_width):
    for law in (
        pp.get_dist(P.II, m=1e18, a=half_width, loc=center),
        pp.get_dist(P.XII, m=1e18, n=1e18, sigma=half_width, lambda_=center),
    ):
        assert law.cdf(center) == law.sf(center) == 0.5
        assert law.ppf(0.5) == law.isf(0.5) == center
        assert law.cdf_extended(law.ppf_extended(0.5)) == 0.5
        assert law.pdf(center) == pytest.approx(1e9 / (math.sqrt(math.pi) * half_width), rel=2e-13)
        np.testing.assert_array_equal(law.cdf([center, center]), [0.5, 0.5])
        np.testing.assert_array_equal(law.isf([0.5, 0.5]), [center, center])
