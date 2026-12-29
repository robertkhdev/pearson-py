"""Regression checks from independently specified distributions and moment tuples."""

import json
import math
import pickle
import warnings
from fractions import Fraction

import mpmath as mp
import numpy as np
import pytest

from pearson_py import PearsonPrecisionWarning, PrecisionError, from_moments, get_dist
from pearson_py import PearsonType as P
from pearson_py.types._beta_numerics import BetaQuantilePrecisionWarning

pytestmark = [pytest.mark.numerical, pytest.mark.reference]


def _standard_targets(skew, kurt, order=6):
    """Standardized Pearson recurrence from the inputs, independent of recovered shapes."""
    with mp.workdps(70):
        s, k = mp.mpf(skew), mp.mpf(kurt)
        b2 = (2 * k - 3 * s * s - 6) / (10 * k - 12 * s * s - 18)
        b0, b1 = 1 - 3 * b2, s * (1 - 4 * b2) / 2
        moments = [mp.mpf(1), mp.mpf(0), mp.mpf(1), s, k]
        for j in range(5, order + 1):
            assert 1 - (j + 1) * b2 > 0
            moments.append((j - 1) * (b0 * moments[-2] + b1 * moments[-1]) / (1 - (j + 1) * b2))
        return np.array(moments, dtype=float)


@pytest.mark.parametrize("s", [1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0])
@pytest.mark.parametrize("offset", [-0.01, -1e-4, -1e-6, -1e-8, 0, 1e-8, 1e-6, 1e-4, 0.01])
def test_moment_grid_across_gamma_boundary(s, offset):
    kurt = 3 + 1.5 * s * s + offset
    expected = _standard_targets(s, kurt)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = from_moments(0, 1, s, kurt)
        observed = np.array([d.moment(n) for n in range(7)])
        assert np.all(observed[::2] >= 0)
        np.testing.assert_allclose(observed, expected, atol=2e-10, rtol=2e-11)
        assert d.stats(moments="k") + 3 == pytest.approx(kurt, abs=2e-10, rel=0)


@pytest.mark.parametrize(
    "kind,kwargs,numerator",
    [
        (P.V, {"m": 5.0001}, 1),
        (P.VI, {"m": 2, "n": 5.0001}, 720),
        (P.XI, {"m": 5.0001}, 120),
    ],
)
def test_finite_one_sided_moment_near_divergence(kind, kwargs, numerator):
    d = get_dist(kind, **kwargs)
    assert d.moment(5) == pytest.approx(
        numerator / math.prod(5.0001 - i for i in range(1, 6)), rel=2e-12
    )
    assert d.moment(6) == math.inf


def test_beta_prime_moment_from_independent_beta_ratios():
    law = from_moments(0, 1, 1, 4.51)
    t = law._spec
    with mp.workdps(80):
        a, b, w, loc = map(mp.mpf, map(float, [t.m, t.n, t.theta, t.loc]))
        value = mp.fsum(
            mp.binomial(6, j) * loc ** (6 - j) * w**j * mp.beta(a + j, b - j) / mp.beta(a, b)
            for j in range(7)
        )
    assert law.moment(6) == pytest.approx(float(value), rel=2e-13)


@pytest.mark.parametrize("shape", [0.6, 0.51, 0.5001, 0.500001, 0.5000000001, np.nextafter(0.5, 1)])
@pytest.mark.parametrize("nu", [1, 5, 20])
def test_type_iv_near_integrability_limit(nu, shape):
    # In y=pi/2-atan(x), remove the singular y**(p-1) term analytically.
    with mp.workdps(80):
        m = mp.mpf(float(shape))
        p = 2 * m - 1
        h = mp.pi / 2
        c = 2 ** (2 * m - 2) * abs(mp.gamma(m + mp.j * nu / 2)) ** 2 / (mp.pi * mp.gamma(p))

        def remainder(y):
            return y ** (p - 1) * mp.expm1((p - 1) * mp.log(mp.sinc(y)) + nu * y)

        sf = float(c * mp.exp(-nu * h) * (h**p / p + mp.quad(remainder, [0, h])))
    for sign in [-1, 1]:
        law = get_dist(P.IV, m=shape, nu=sign * nu)
        assert law.pdf(0) == pytest.approx(float(c), rel=2e-11, abs=0)
        tail, logtail = (law.sf, law.logsf) if sign == 1 else (law.cdf, law.logcdf)
        assert tail(0) == pytest.approx(sf, rel=2e-10, abs=0)
        np.testing.assert_allclose(logtail([0.0, 0.0]), math.log(sf), atol=2e-10, rtol=0)


@pytest.mark.parametrize("skew", [1e-8, 1e-7, 1e-6, 1e-4])
def test_nearly_normal_gamma_density(skew):
    law = from_moments(0, 1, skew, 3 + 1.5 * skew**2)
    t = law._spec
    other = get_dist(P.III, k=t.k, theta=t.theta, loc=t.loc)
    with mp.workdps(80):
        k, w, loc = map(mp.mpf, [t.k, t.theta, t.loc])

        def logpdf(x):
            z = (mp.mpf(x) - loc) / w
            return float((k - 1) * mp.log(z) - z - mp.loggamma(k) - mp.log(w))

        points = [-3.0, 0.0, 0.2, 4.0]
        expected = [logpdf(x) for x in points]
    for d in [law, other]:
        np.testing.assert_allclose(d.logpdf(points), expected, rtol=0, atol=2e-11)
        np.testing.assert_allclose(d.pdf(points), np.exp(expected), rtol=2e-11, atol=0)
        assert d.pdf(0) == pytest.approx(math.exp(expected[1]), rel=2e-11)


@pytest.mark.parametrize(
    "kind,kwargs",
    [
        (P.I, {"a": 1, "b": 0.5, "loc": -1}),
        (P.IX, {"m": 0.5}),
        (P.XII, {"m": 1, "n": 0.5, "lambda_": -0.5, "sigma": 0.5}),
    ],
)
def test_beta_equivalents_at_interior_point(kind, kwargs):
    d = get_dist(kind, **kwargs)
    assert d.pdf(-1e-20) == pytest.approx(5e9, rel=1e-13)
    np.testing.assert_allclose(d.logpdf([-1e-20, -1e-60]), np.log([5e9, 5e29]), rtol=1e-13)
    assert d.pdf(0) == math.inf
    assert d.pdf(1e-20) == 0


@pytest.mark.parametrize(
    "kind,kwargs",
    [
        (P.I, {"a": 1, "b": 0.05, "loc": -1}),
        (P.IX, {"m": 0.05}),
        (P.XII, {"m": 1, "n": 0.05, "lambda_": -0.5, "sigma": 0.5}),
    ],
)
def test_beta_sampling_preserves_endpoint_distance(kind, kwargs):
    d = get_dist(kind, **kwargs)
    q = np.random.RandomState(42).uniform(size=(16, 16))
    with warnings.catch_warnings():
        warnings.simplefilter("error", BetaQuantilePrecisionWarning)
        x = d.rvs(size=q.shape, random_state=42)
    assert np.all(x < 0)
    np.testing.assert_allclose(x, -((1 - q) ** 20), rtol=1e-10, atol=0)


def test_unresolvable_small_quantile_warns():
    d = get_dist(P.I, a=0.1, b=1, loc=1)
    with pytest.warns(BetaQuantilePrecisionWarning, match="probability_bracket=") as record:
        assert d.ppf(1e-4) == 1
    other = (math.nextafter(1, 2) - 1) ** 0.1
    bracket = json.loads(str(record[0].message).split("probability_bracket=")[1])
    np.testing.assert_allclose(bracket, [0, other], rtol=2e-14, atol=0)


@pytest.mark.parametrize("nu", [460, 500])
def test_type_iv_log_tail_at_probability_underflow(nu):
    # Independent integral with v = nu*atan(x). The omitted angle interval
    # above pi/4 contributes at most exp(-nu*pi/4)*pi/(2*p) before normalization.
    with mp.workdps(80):
        m = mp.mpf(0.5001)
        p = 2 * m - 1
        log_c = (
            (p - 1) * mp.log(2)
            + 2 * mp.re(mp.loggamma(m + mp.j * nu / 2))
            - mp.log(mp.pi)
            - mp.loggamma(p)
        )
        mass = (
            mp.quad(lambda v: mp.exp(-v) * mp.cos(v / nu) ** (p - 1), [0, 8, 64, nu * mp.pi / 4])
            / nu
        )
        expected = float(log_c + mp.log(mass))
    d = get_dist(P.IV, m=0.5001, nu=nu)
    assert d.logsf(0) == pytest.approx(expected, abs=2e-10, rel=0)
    assert d.sf(0) == math.exp(expected)


@pytest.mark.parametrize("skew,kurt", [(1e-6, 3 + 1.5e-12), (0.1, 3.015001), (1, 4.51), (0.5, 4)])
def test_reflection_of_shifted_raw_moments(skew, kurt):
    reflected = from_moments(2, 4, -skew, kurt)
    unit = _standard_targets(skew, kurt)
    for n in range(7):
        expected = math.fsum(math.comb(n, j) * 2**n * (-1) ** j * unit[j] for j in range(n + 1))
        assert reflected.moment(n) == pytest.approx(expected, abs=1e-7, rel=2e-8)


@pytest.mark.parametrize(
    "kind,params",
    [
        (P.IV, dict(m=3, nu=1)),
        (P.V, dict(m=5)),
        (P.VI, dict(m=2, n=5)),
        (P.VII, dict(nu=5)),
        (P.XI, dict(m=5)),
    ],
)
def test_divergence_at_exact_fifth_order_boundary(kind, params):
    d = get_dist(kind, loc=-3, **params)
    assert d.moment_existence_limit(strict=True) == 5
    assert d.moment_exists(4)
    assert not d.moment_exists(5)
    assert math.isfinite(d.moment(4))
    if kind in {P.IV, P.VII}:
        assert math.isnan(d.moment(5))
    else:
        assert d.moment(5) == math.inf
    assert d.moment(6) == math.inf


def test_broadcast_seeded_beta_generator_and_direct_tail():
    from pearson_py.distributions import TypeI

    b = np.array([0.05, 0.5, 1.0])
    d = TypeI(1, b, loc=-1)
    u = np.random.default_rng(42).uniform(size=(64, 3))
    x = d.rvs(size=(64, 3), random_state=np.random.default_rng(42))
    np.testing.assert_allclose(x, -((1 - u) ** (1 / b)), rtol=1e-10, atol=0)
    np.testing.assert_array_equal(x, d.ppf(u))
    np.testing.assert_allclose(d.isf(1 - u), x, rtol=1e-10, atol=0)
    np.testing.assert_allclose(d.pdf(-1e-20), b * (1e-20) ** (b - 1), rtol=1e-13)
    assert d.rvs(size=(0, 3), random_state=42).shape == (0, 3)
    np.testing.assert_allclose(d.moment(2), b / (b + 2))
    assert np.isscalar(TypeI(1, 0.5, loc=-1).rvs(random_state=42))


def test_bounded_density_limits_and_subnormal_coordinate():
    d = get_dist(P.I, a=0.5, b=1, scale=1e100)
    x = math.nextafter(0, 1)
    assert d.pdf(-x) == 0.0
    assert d.logpdf(-x) == -math.inf
    expected = -math.log(2) - 0.5 * (math.log(x) + math.log(1e100))
    assert d.logpdf(x) == pytest.approx(expected, rel=0, abs=2e-12)
    assert d.pdf(x) == pytest.approx(math.exp(expected), rel=2e-12)
    np.testing.assert_equal(get_dist(P.VIII, m=0.5).pdf([-1, 1]), [math.inf, math.inf])
    np.testing.assert_equal(get_dist(P.I, a=1, b=1, scale=2).pdf([0, 2]), [0.5, 0.5])
    np.testing.assert_equal(get_dist(P.II, m=1).pdf([-1, 1]), [0.0, 0.0])


@pytest.mark.parametrize("s", [1e-8, -1e-8])
def test_gamma_density_across_reflection_and_shift(s):
    law = from_moments(1, 4, s, 3)
    assert law.pdf(1) == pytest.approx(1 / math.sqrt(8 * math.pi), rel=1e-12)
    assert law.moment(2) == pytest.approx(5, rel=2e-8)


@pytest.mark.parametrize("k,theta", [(1023.0, 0.1), (1024.0, 0.1), (1e24, 0.1234), (1e32, 0.1)])
def test_large_gamma_density_keeps_mean_roundoff(k, theta):
    x = k * theta
    with mp.workdps(100):
        y = mp.mpf(x) / theta
        expected = float((mp.mpf(k) - 1) * mp.log(y) - y - mp.loggamma(k) - mp.log(theta))
    law = get_dist(P.III, k=k, theta=theta)
    assert law.logpdf(x) == pytest.approx(expected, abs=2e-11, rel=0)
    assert law.pdf(x) == pytest.approx(math.exp(expected), rel=2e-11, abs=0)


@pytest.mark.parametrize("skew", [1e-5, 1e-4, 1e-3, 0.01, 0.05, 0.1, 0.5, 1.0])
def test_concentrated_beta_log_density_on_gamma_boundary(skew):
    law = from_moments(0, 1, skew, 3 + 1.5 * skew**2 - 1e-8)
    shape = law._spec
    assert law.kind == P.I
    x = [-1.0, 0.0, 1.0, 4.0]
    with mp.workdps(80):
        a, b, loc, w = map(mp.mpf, [shape.a, shape.b, shape.loc, shape.scale])

        def reference(value):
            t = (mp.mpf(value) - loc) / w
            return float((a - 1) * mp.log(t) + (b - 1) * mp.log1p(-t) - mp.log(mp.beta(a, b) * w))

        expected = [reference(v) for v in x]
    np.testing.assert_allclose(law.logpdf(x), expected, atol=2e-10, rtol=0)
    np.testing.assert_allclose(law.pdf(x), np.exp(expected), rtol=2e-10, atol=0)


def _integer_tail_cases():
    # Intersect the standardized recurrence's zero denominator with the
    # tenth-spaced (squared skewness, kurtosis) lattice using integers only.
    cases = []
    for n in range(5, 11):
        for i in range(41):
            j, remainder = divmod((n - 3) * (3 * i + 60) + 60, 2 * (n - 4))
            if remainder == 0 and i + 11 <= j <= 140:
                cases.append((i, j, n))
    assert len(cases) == 93
    return cases


@pytest.mark.parametrize("i,j,n", _integer_tail_cases())
def test_tail_cutoff_and_neighbors_from_moments(i, j, n):
    skew, kurt = math.sqrt(0.1 * i), 0.1 * j
    law = from_moments(0, 1, skew, kurt)
    assert law.moment_exists(n - 1, strict=True)
    assert not law.moment_exists(n + 1, strict=True)
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        assert law.moment_existence_limit() == n
        assert not law.moment_exists(n)
        raw = law.moment(n)
    if n % 2 and law.kind in {P.IV, P.VII}:
        assert math.isnan(raw)
    else:
        assert raw == math.inf
    # Exact binary equality is decisive. Only rounded inputs are ambiguous.
    s, k = Fraction(skew), Fraction(kurt)
    exact = 6 * (k - s * s - 1) == (n - 1) * (2 * k - 3 * s * s - 6)
    assert [note.category for note in notes] == ([] if exact else [PearsonPrecisionWarning] * 3)
    for offset in [-1e-8, 1e-8]:
        nearby = from_moments(0, 1, skew, kurt + offset)
        assert nearby.moment_exists(n, strict=True) == (offset < 0)
        assert math.isfinite(nearby.moment(n, strict=True)) == (offset < 0)
        assert (nearby.moment_existence_limit(strict=True) > n) == (offset < 0)


def test_moment_precision_policy_survives_pickle_and_preserves_explicit_shape():
    law = from_moments(0, 1, math.sqrt(2), 7.5)
    for d in [law, pickle.loads(pickle.dumps(law))]:
        for method, args in [
            (d.moment, (10,)),
            (d.moment_exists, (10,)),
            (d.moment_existence_limit, ()),
        ]:
            with pytest.raises(PrecisionError, match="existence boundary"):
                method(*args, strict=True)
        with pytest.warns(PearsonPrecisionWarning):
            assert d.moment(10) == math.inf
    for m in [math.nextafter(5.5, 0), 5.5, math.nextafter(5.5, math.inf)]:
        explicit = get_dist(P.IV, m=m, nu=-4)
        assert explicit.moment_exists(10, strict=True) == (m > 5.5)
        assert math.isfinite(explicit.moment(10, strict=True)) == (m > 5.5)
        assert explicit.moment_existence_limit(strict=True) == 2 * m - 1


def test_exact_and_reflected_cutoffs():
    d = from_moments(0, 1, 0, 6)
    assert d.moment_existence_limit(strict=True) == 6
    assert not d.moment_exists(6, strict=True)
    assert d.moment(6, strict=True) == math.inf
    reflected = from_moments(2, 4, -2, 11.4)
    assert reflected.kind == P.VI
    with pytest.warns(PearsonPrecisionWarning):
        assert reflected.moment(9) == -math.inf
    with pytest.raises(PrecisionError):
        reflected.moment_exists(9, strict=True)
    assert reflected.moment(10, strict=True) == math.inf


def test_existence_broadcast_and_overflow_are_independent():
    from pearson_py.distributions import TypeVII

    law = TypeVII(nu=[4, 5, 6], loc=[[0], [2]])
    np.testing.assert_array_equal(law.moment_exists(5), [[False, False, True]] * 2)
    np.testing.assert_array_equal(law.moment_existence_limit(), [[4, 5, 6]] * 2)
    np.testing.assert_array_equal(np.isfinite(law.moment(5)), law.moment_exists(5))
    normal = get_dist(P.NORMAL, scale=1e100)
    assert normal.moment_existence_limit() == math.inf
    assert normal.moment_exists(4)
    assert normal.moment(4) == math.inf
    with pytest.raises(ValueError, match="nonnegative integer"):
        normal.moment_exists(1.5)
    with pytest.raises(ValueError, match="boolean"):
        normal.moment_exists(5, strict="false")


def test_extreme_bounded_quartile_reports_adjacent_float_bracket():
    law = from_moments(0, 1, math.sqrt(3.4), 4.5)
    lower = law.support()[0]
    adjacent = math.nextafter(lower, math.inf)
    upper_prob = law.cdf(adjacent)
    assert law.cdf(lower) == 0 and 0.5 < upper_prob < 0.51
    for inverse, target, expected in [
        (law.ppf, 0.25, [0, upper_prob]),
        (law.isf, 0.75, [1 - upper_prob, 1]),
    ]:
        with pytest.warns(BetaQuantilePrecisionWarning, match="probability_bracket=") as notes:
            assert inverse(target) == lower
        bracket = json.loads(str(notes[0].message).split("probability_bracket=")[1])
        np.testing.assert_allclose(bracket, expected, atol=1e-14, rtol=0)


@pytest.mark.parametrize("i,j,n", _integer_tail_cases())
def test_resolvable_floats_near_integer_tail_limit(i, j, n):
    # Probe the first six representable values in each direction, including
    # inputs whose fitted shape rounds back onto the integer. Independently
    # bound the recurrence denominator over the four input corners.
    skew = math.sqrt(0.1 * i)
    for direction in [-math.inf, math.inf]:
        kurt = 0.1 * j
        for _ in range(6):
            kurt = math.nextafter(kurt, direction)
            law = from_moments(3, 4, -skew, kurt)
            margins = []
            for s in [math.nextafter(skew, 0), math.nextafter(skew, math.inf)]:
                for k in [math.nextafter(kurt, 0), math.nextafter(kurt, math.inf)]:
                    x, y = Fraction(s) ** 2, Fraction(k)
                    margins.append(6 * (y - x - 1) - (n - 1) * (2 * y - 3 * x - 6))
            if min(margins) <= 0 <= max(margins):
                with pytest.raises(PrecisionError):
                    law.moment_exists(n, strict=True)
                with pytest.warns(PearsonPrecisionWarning):
                    assert not math.isfinite(law.moment(n))
                continue
            finite = min(margins) > 0
            assert law.moment_exists(n, strict=True) == finite
            value = law.moment(n, strict=True)
            assert math.isfinite(value) == finite
            if finite:
                centered = _standard_targets(skew, kurt, n)
                expected = math.fsum(
                    math.comb(n, r) * 3 ** (n - r) * (-2) ** r * centered[r] for r in range(n + 1)
                )
                assert value == pytest.approx(expected, rel=2e-13, abs=1e-12)


def test_inverse_gamma_cutoff_uses_skew_on_classification_band():
    # m=11 gives exactly representable skewness. Type V recovers its shape
    # from skewness alone even when the kurtosis is slightly off the curve.
    kurt = 3 + (30 * 11 - 66) / (8 * 7)
    for offset in [0, 1e-11, -1e-11]:
        law = from_moments(0, 1, -1.5, kurt + offset)
        assert law.kind == P.V
        assert law.moment_existence_limit(strict=True) == 11
        assert not law.moment_exists(11, strict=True)
        assert law.moment(11, strict=True) == -math.inf
    law = from_moments(0, 1, math.nextafter(1.5, 0), kurt)
    with pytest.raises(PrecisionError):
        law.moment_existence_limit(strict=True)
    with pytest.warns(PearsonPrecisionWarning):
        assert law.moment(11) == math.inf
