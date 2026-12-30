"""High-precision distribution checks using direct integrals and analytic inverses."""

import math

import mpmath as mp
import numpy as np
import pytest

import pearson_py as pp
from pearson_py import PearsonType as P

pytestmark = [
    pytest.mark.numerical,
    pytest.mark.reference,
    pytest.mark.filterwarnings("error::RuntimeWarning"),
]

M = mp.mpf


def _beta_mass(a, b, w):
    return mp.betainc(a, b, 0, w, regularized=True)


def _reference(kind, parameters, u):
    """Return log density, CDF, SF. No SciPy or production evaluation here."""
    a, b = map(M, parameters)
    if kind == "NORMAL":
        return (
            -mp.log(2 * mp.pi) / 2 - u * u / 2,
            mp.erfc(-u / mp.sqrt(2)) / 2,
            mp.erfc(u / mp.sqrt(2)) / 2,
        )
    if kind == "IV":
        # m=1. The angle has a truncated exponential distribution.
        left = mp.atan2(1, -u)
        right = mp.atan2(1, u)
        norm = -mp.expm1(-b * mp.pi)
        return (
            mp.log(b / norm) - b * left - mp.log1p(u * u),
            -mp.expm1(-b * left) / norm,
            mp.exp(-b * left) * -mp.expm1(-b * right) / norm,
        )
    if kind == "VII":
        dens = (
            mp.loggamma((a + 1) / 2)
            - mp.loggamma(a / 2)
            - mp.log(mp.pi * a) / 2
            - (a + 1) / 2 * mp.log1p(u * u / a)
        )
        small = _beta_mass(a / 2, M(".5"), a / (a + u * u)) / 2
        return (dens, small, 1 - small) if u < 0 else (dens, 1 - small, small)
    if kind in ["III", "V", "X"]:
        v = 1 / u if kind == "V" else u
        dens = (a - 1) * mp.log(v) - v - mp.loggamma(a)
        p = (
            mp.gammainc(a, 0, v, regularized=True)
            if v < 10
            else 1 - mp.gammainc(a, v, mp.inf, regularized=True)
        )
        s = mp.gammainc(a, v, mp.inf, regularized=True)
        return (dens + 2 * mp.log(v), s, p) if kind == "V" else (dens, p, s)
    if kind in ("XI", "VI"):
        t = u / (1 + u)
        w = 1 / (1 + u)
        logpdf = (a - 1) * mp.log(u) - (a + b) * mp.log1p(u) - mp.log(mp.beta(a, b))
    else:
        t = u
        w = 1 - u
        logpdf = (a - 1) * mp.log(u) + (b - 1) * mp.log1p(-u) - mp.log(mp.beta(a, b))
    if t <= M("0.5"):
        p = _beta_mass(a, b, t)
        s = 1 - p
    else:
        s = _beta_mass(b, a, w)
        p = 1 - s
    return logpdf, p, s


def _families():
    yield "NORMAL", {}, (1, 1)
    for a, b in [(0.125, 2.25), (3, 4), (0.5, 0.5), (5, 0.25)]:
        yield "I", dict(a=a, b=b), (a, b)
    for a in [0.25, 1, 6]:
        yield "II", dict(m=a), (a + 1, a + 1)
    for a in [0.125, 0.5, 1, 2.5, 6, 32]:
        yield "III", dict(k=a), (a, 1)
    for b in [-2.0, 0.25, 3.0]:
        yield "IV", dict(m=1, nu=b), (1, b)
    for a in [0.125, 0.5, 1, 2.5, 6, 32]:
        yield "V", dict(m=a), (a, 1)
    for a, b in [(0.125, 3), (0.5, 0.5), (2.25, 1), (1.0, 2.0), (5, 0.25), (3.25, 5.75)]:
        yield "VI", dict(m=a, n=b), (a, b)
    for a in [0.125, 0.5, 1, 1.5, 2, 5, 12, 30, 100, 500]:
        yield "VII", dict(nu=a), (a, 1)
    for a in [0.125, 0.5, 0.95, 1.0]:
        yield "VIII", dict(m=a), (a, a)
    for b in [0.125, 0.5, 0.875]:
        yield "IX", dict(m=b), (1, b)
    yield "X", {}, (1, 1)
    for b in [1.1, 2.0, 8.0]:
        yield "XI", dict(m=b), (1, b)
    for a, b in [(0.25, 0.5), (4, 2.25), (7, 0.25)]:
        yield "XII", dict(m=a, n=b), (a, b)


def _points(kind):
    if kind in ("I", "II", "VIII", "IX", "XII"):
        return 2.0 if kind in ("II", "VIII", "XII") else 1.0, [
            1e-280,
            1e-120,
            1e-50,
            1e-12,
            0.01,
            0.25,
            0.5,
            0.75,
            0.99,
            1 - 1e-12,
            math.nextafter(1.0, 0.0),
        ]
    if kind in ("NORMAL", "IV", "VII"):
        xs = [0.25, 1.0, 4.0, 10.0, 35.0, 38.0, 39.0, 50.0]
        if kind != "NORMAL":
            xs += [1e4, 1e20, 1e60, 1e80, 1e120, 1e155, 1e160, 1e200, 1e280]
        return 1.0, [-x for x in xs[::-1]] + xs
    return 1.0, [
        1e-280,
        1e-155,
        1e-120,
        1e-30,
        1e-12,
        0.001,
        0.125,
        1.0,
        9.0,
        100.0,
        500.0,
        730.0,
        760.0,
        1000.0,
        1e4,
        1e30,
        1e80,
        1e120,
        1e160,
        1e280,
    ]


@pytest.mark.parametrize("kind, kw, pair", list(_families()))
def test_independent_physical_grid(kind, kw, pair):
    """Compare individual tails, allowing ordinary underflow only near float64 zero."""
    with mp.workdps(90):
        width, points_u = _points(kind)
        center = 1 if kind in ("II", "VIII", "IX", "XII") else 0
        # These affine maps are binary powers, so generating x does not round u.
        for u in points_u:
            density, p, s = _reference(kind, pair, M(u))
            for scale in [1.0, 2.0**-65, 2.0**65]:
                x = scale * width * u
                params = dict(**kw, loc=center * scale, scale=scale)
                law = pp.get_dist(getattr(pp.PearsonType, kind), **params)
                logpdf = density - mp.log(scale * width)
                items = [
                    ("pdf", x, float(mp.exp(logpdf))),
                    ("logpdf", x, float(logpdf)),
                    ("cdf", x, float(p)),
                    ("sf", x, float(s)),
                    ("logcdf", x, float(mp.log(p))),
                    ("logsf", x, float(mp.log(s))),
                ]
                if 1e-300 <= float(min(p, s)) <= 0.5:
                    items.append(("ppf" if p < s else "isf", float(min(p, s)), x))
                for method, arg, expected in items:
                    value = float(getattr(law, method)(arg))
                    if method.startswith("log"):
                        close = math.isclose(value, expected, abs_tol=2e-10, rel_tol=1e-12)
                    else:
                        rtol = 2e-8 if method in ("ppf", "isf") else 2e-10
                        close = math.isclose(value, expected, abs_tol=5e-323, rel_tol=rtol)
                    assert close, (params, method, arg, expected, value)


def test_inverse_gamma_and_student_original_tail_cases():
    v = pp.get_dist(P.V, m=1, beta=1)
    cauchy = pp.get_dist(P.VII, nu=1)
    student = pp.get_dist(P.VII, nu=5)
    with mp.workdps(80):
        q = mp.mpf(1e-120)
        x = mp.mpf(1e80)
        log_sf = float(mp.log(_beta_mass(mp.mpf("2.5"), mp.mpf("0.5"), 5 / (5 + x * x)) / 2))
        for method, arg, expected in [
            (v.logcdf, 0.001, -1000.0),
            (cauchy.sf, 1e160, math.atan(1e-160) / math.pi),
            (cauchy.cdf, -1e160, math.atan(1e-160) / math.pi),
            (cauchy.isf, float(q), float(mp.cot(mp.pi * q))),
            (cauchy.ppf, float(q), -float(mp.cot(mp.pi * q))),
            (student.logsf, float(x), log_sf),
            (student.logcdf, -float(x), log_sf),
            (pp.from_moments(0, 5 / 3, 0, 9).logsf, float(x), log_sf),
        ]:
            assert math.isclose(method(arg), expected, rel_tol=2e-13)
            np.testing.assert_allclose(method([arg, arg]), expected, rtol=2e-13, atol=0)


def test_inverse_gamma_swap_and_broadcast():
    x = np.array([0.0, 0.001, 1.0, 1e160, np.inf, np.nan])
    shapes = np.array([[1.0], [2.0], [5.0]])
    actual = pp.TypeV.logcdf(x, shapes)
    np.testing.assert_allclose(
        actual[:, 1],
        [-1000 + math.log(sum(1000**i / math.factorial(i) for i in range(k))) for k in (1, 2, 5)],
        rtol=2e-14,
    )
    assert np.all(np.isneginf(actual[:, 0])) and np.all(actual[:, -2] == 0)
    assert np.isnan(actual[:, -1]).all()
    assert math.isclose(
        pp.TypeV.logsf(1e160, 5), -800 * math.log(10) - math.lgamma(6), rel_tol=1e-14
    )


@pytest.mark.parametrize("method", ["ppf", "isf"])
def test_student_median_symmetry_and_invalid_entries(method):
    q = np.array([0.0, 1e-300, 0.1, math.nextafter(0.5, 0.0), 0.5, 0.9, 1.0, -1.0, np.nan])
    actual = getattr(pp.TypeVII, method)(q, np.array([[1.0], [5.0], [-1.0]]))
    with mp.workdps(80):
        expected = [float(mp.cot(mp.pi * mp.mpf(v))) for v in q[1:4]]
    sign = 1 if method == "isf" else -1
    np.testing.assert_allclose(actual[0, 1:4], np.array(expected) * sign, atol=0, rtol=3e-13)
    assert np.all(actual[:2, 4] == 0)
    assert np.all(actual[:2, 0] == sign * np.inf) and np.all(actual[:2, 6] == -sign * np.inf)
    assert np.isnan(actual[2]).all() and np.isnan(actual[:, 7:]).all()


def test_scaled_quantiles_before_rounding_in_unit_coordinates():
    with mp.workdps(80):
        q = mp.mpf(1e-50)
        # At this q the correction to the leading gamma term is below 1e-390.
        tiny = (q * mp.gamma(mp.mpf("1.125"))) ** 8
        assert math.isclose(
            pp.TypeIII.ppf(float(q), 0.125, scale=1e200), float(1e200 * tiny), rel_tol=3e-13
        )
        assert math.isclose(
            pp.TypeV.isf(float(q), 0.125, scale=1e-200), float(1e-200 / tiny), rel_tol=3e-13
        )
        p = mp.mpf(1e-320)
        assert math.isclose(
            pp.TypeVII.isf(float(p), 1, scale=1e-100),
            float(1e-100 * mp.cot(mp.pi * p)),
            rel_tol=3e-13,
        )
        assert math.isclose(
            pp.TypeVI.isf(float(p), 1, 1, scale=1e-100), float(1e-100 * (1 - p) / p), rel_tol=3e-13
        )


@pytest.mark.parametrize(
    "kind,pair,params",
    [
        (P.V, (0.125, 1), dict(m=0.125)),
        (P.VI, (0.125, 0.125), dict(m=0.125, n=0.125)),
        (P.VII, (0.125, 1), dict(nu=0.125)),
        (P.XI, (1, 1.1), dict(m=1.1)),
    ],
)
def test_scaled_ratio_overflow_and_physical_density(kind, pair, params):
    law = pp.get_dist(kind, **params, scale=1e-200)
    with mp.workdps(90):
        log_density, _, s = _reference(kind.name, pair, M(1e200) / M(1e-200))
        log_density -= mp.log(1e-200)
        for op, expected in [
            ("logpdf", log_density),
            ("pdf", mp.exp(log_density)),
            ("sf", s),
            ("logsf", mp.log(s)),
        ]:
            assert math.isclose(getattr(law, op)(1e200), float(expected), rel_tol=4e-13)


def test_concentrated_beta_prime_and_subnormal_targets():
    # Near the median the symmetric beta-prime density is 2**(-2a)/B(a,a).
    a = 1e9
    law = pp.get_dist(P.VI, m=a, n=a)
    with mp.workdps(80):
        expected = float(mp.exp(-2 * a * mp.log(2) - mp.log(mp.beta(a, a))))
    assert math.isclose(law.pdf(1), expected, rel_tol=2e-13)
    assert law.cdf(1) == law.sf(1) == 0.5
    for m, n in [(a, a), (200.0, 500.0), (1e4, a)]:
        law = pp.get_dist(P.VI, m=m, n=n)
        q = np.array([1e-320, 1e-200, 0.01, 0.25, 0.5])
        for tail, inverse in [(law.logcdf, law.ppf), (law.logsf, law.isf)]:
            np.testing.assert_allclose(tail(inverse(q)), np.log(q), atol=2e-10, rtol=1e-11)
