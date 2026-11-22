"""Independent high-precision reference helpers for curated Pearson cases."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass

import mpmath as mp

from pearson_py.distributions import TypeI, TypeII, TypeIV, TypeIX, TypeV, TypeVI, TypeVIII, TypeXII

MP_DPS = 80
mp.mp.dps = MP_DPS

MPFunction = Callable[[mp.mpf], mp.mpf]


@dataclass(frozen=True)
class HighPrecisionOracleCase:
    name: str
    pearson_type: str
    dist_factory: Callable[[], object]
    pdf: MPFunction
    cdf: MPFunction
    ppf: MPFunction
    moments: tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf]
    cdf_points: tuple[float, ...]
    quantiles: tuple[float, ...] = (0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999)


def _beta_fn(a: mp.mpf, b: mp.mpf) -> mp.mpf:
    return mp.beta(a, b)


def _regularized_betainc(a: mp.mpf, b: mp.mpf, t: mp.mpf) -> mp.mpf:
    if t <= 0:
        return mp.mpf("0")
    if t >= 1:
        return mp.mpf("1")
    return mp.betainc(a, b, 0, t, regularized=True)


def _bisect_ppf(cdf: MPFunction, q: mp.mpf, lo: mp.mpf, hi: mp.mpf, *, steps: int = 240) -> mp.mpf:
    if q <= 0:
        return lo
    if q >= 1:
        return hi
    left = mp.mpf(lo)
    right = mp.mpf(hi)
    for _ in range(steps):
        mid = (left + right) / 2
        if cdf(mid) < q:
            left = mid
        else:
            right = mid
    return (left + right) / 2


def _central_moments_from_raw(
    raw: tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf, mp.mpf],
) -> tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
    mass, raw1, raw2, raw3, raw4 = raw
    mean = raw1 / mass
    centered2 = raw2 - 2 * mean * raw1 + mean**2 * mass
    var = centered2 / mass
    centered3 = raw3 - 3 * mean * raw2 + 3 * mean**2 * raw1 - mean**3 * mass
    centered4 = raw4 - 4 * mean * raw3 + 6 * mean**2 * raw2 - 4 * mean**3 * raw1 + mean**4 * mass
    skew = centered3 / mass / (var ** mp.mpf("1.5"))
    kurt = centered4 / mass / (var**2)
    return mean, var, skew, kurt


def _raw_to_central_from_unit_raw(
    raw_unit: Callable[[int], mp.mpf],
    *,
    loc: mp.mpf,
    scale: mp.mpf,
) -> tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
    raw = tuple(
        sum(
            mp.binomial(power, j) * (loc ** (power - j)) * (scale**j) * raw_unit(j)
            for j in range(power + 1)
        )
        for power in range(5)
    )
    return _central_moments_from_raw(raw)  # type: ignore[arg-type]


def _beta_moments(
    a: mp.mpf, b: mp.mpf, loc: mp.mpf, scale: mp.mpf
) -> tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
    return _raw_to_central_from_unit_raw(
        lambda power: mp.rf(a, power) / mp.rf(a + b, power),
        loc=loc,
        scale=scale,
    )


def beta_pdf(a: float, b: float, loc: float, scale: float) -> MPFunction:
    aa = mp.mpf(str(a))
    bb = mp.mpf(str(b))
    ll = mp.mpf(str(loc))
    ss = mp.mpf(str(scale))
    beta_ab = _beta_fn(aa, bb)

    def pdf(x: mp.mpf) -> mp.mpf:
        t = (mp.mpf(x) - ll) / ss
        if t <= 0 or t >= 1:
            return mp.mpf("0")
        return t ** (aa - 1) * (1 - t) ** (bb - 1) / (beta_ab * ss)

    return pdf


def beta_cdf(a: float, b: float, loc: float, scale: float) -> MPFunction:
    aa = mp.mpf(str(a))
    bb = mp.mpf(str(b))
    ll = mp.mpf(str(loc))
    ss = mp.mpf(str(scale))

    def cdf(x: mp.mpf) -> mp.mpf:
        return _regularized_betainc(aa, bb, (mp.mpf(x) - ll) / ss)

    return cdf


def beta_ppf(a: float, b: float, loc: float, scale: float) -> MPFunction:
    aa = mp.mpf(str(a))
    bb = mp.mpf(str(b))
    ll = mp.mpf(str(loc))
    ss = mp.mpf(str(scale))

    def ppf(q: mp.mpf) -> mp.mpf:
        t = _bisect_ppf(
            lambda value: _regularized_betainc(aa, bb, value), mp.mpf(q), mp.mpf("0"), mp.mpf("1")
        )
        return ll + ss * t

    return ppf


def inverse_gamma_case(name: str, *, m: float, beta: float, loc: float) -> HighPrecisionOracleCase:
    mm = mp.mpf(str(m))
    bb = mp.mpf(str(beta))
    ll = mp.mpf(str(loc))
    gamma_m = mp.gamma(mm)

    def pdf(x: mp.mpf) -> mp.mpf:
        y = mp.mpf(x) - ll
        if y <= 0:
            return mp.mpf("0")
        return bb**mm / gamma_m * y ** (-mm - 1) * mp.e ** (-bb / y)

    def cdf(x: mp.mpf) -> mp.mpf:
        y = mp.mpf(x) - ll
        if y <= 0:
            return mp.mpf("0")
        return mp.gammainc(mm, bb / y, mp.inf, regularized=True)

    def ppf(q: mp.mpf) -> mp.mpf:
        right = ll + bb
        while cdf(right) < q:
            right = ll + 2 * (right - ll)
        return _bisect_ppf(cdf, mp.mpf(q), ll, right)

    moments = _raw_to_central_from_unit_raw(
        lambda power: bb**power * mp.gamma(mm - power) / gamma_m,
        loc=ll,
        scale=mp.mpf("1"),
    )

    return HighPrecisionOracleCase(
        name=name,
        pearson_type="V",
        dist_factory=lambda: TypeV(m, loc=loc, scale=beta),
        pdf=pdf,
        cdf=cdf,
        ppf=ppf,
        moments=moments,
        cdf_points=(loc + 0.25 * beta, loc + beta, loc + 3.0 * beta),
    )


def beta_prime_case(
    name: str, *, m: float, n: float, theta: float, loc: float
) -> HighPrecisionOracleCase:
    mm = mp.mpf(str(m))
    nn = mp.mpf(str(n))
    tt = mp.mpf(str(theta))
    ll = mp.mpf(str(loc))
    beta_mn = _beta_fn(mm, nn)

    def pdf(x: mp.mpf) -> mp.mpf:
        y = (mp.mpf(x) - ll) / tt
        if y <= 0:
            return mp.mpf("0")
        return y ** (mm - 1) * (1 + y) ** (-mm - nn) / (beta_mn * tt)

    def cdf(x: mp.mpf) -> mp.mpf:
        y = (mp.mpf(x) - ll) / tt
        if y <= 0:
            return mp.mpf("0")
        return _regularized_betainc(mm, nn, y / (1 + y))

    def ppf(q: mp.mpf) -> mp.mpf:
        t = _bisect_ppf(
            lambda value: _regularized_betainc(mm, nn, value), mp.mpf(q), mp.mpf("0"), mp.mpf("1")
        )
        return ll + tt * t / (1 - t)

    moments = _raw_to_central_from_unit_raw(
        lambda power: mp.beta(mm + power, nn - power) / beta_mn,
        loc=ll,
        scale=tt,
    )

    return HighPrecisionOracleCase(
        name=name,
        pearson_type="VI",
        dist_factory=lambda: TypeVI(m, n, loc=loc, scale=theta),
        pdf=pdf,
        cdf=cdf,
        ppf=ppf,
        moments=moments,
        cdf_points=(loc + 0.25 * theta, loc + theta, loc + 4.0 * theta),
    )


def beta_family_case(
    name: str,
    *,
    pearson_type: str,
    a: float,
    b: float,
    loc: float,
    scale: float,
    dist_factory: Callable[[], object],
) -> HighPrecisionOracleCase:
    moments = _beta_moments(mp.mpf(str(a)), mp.mpf(str(b)), mp.mpf(str(loc)), mp.mpf(str(scale)))
    return HighPrecisionOracleCase(
        name=name,
        pearson_type=pearson_type,
        dist_factory=dist_factory,
        pdf=beta_pdf(a, b, loc, scale),
        cdf=beta_cdf(a, b, loc, scale),
        ppf=beta_ppf(a, b, loc, scale),
        moments=moments,
        cdf_points=(loc + 0.1 * scale, loc + 0.5 * scale, loc + 0.9 * scale),
    )


def typeiv_case(
    name: str, *, m: float, nu: float, loc: float, scale: float
) -> HighPrecisionOracleCase:
    mm = mp.mpf(str(m))
    nn = mp.mpf(str(nu))
    ll = mp.mpf(str(loc))
    ss = mp.mpf(str(scale))
    y_min = -mp.pi / 2
    y_max = mp.pi / 2

    def weight(y: mp.mpf) -> mp.mpf:
        return mp.e ** (-nn * y) * mp.cos(y) ** (2 * mm - 2)

    def quad_between(a: mp.mpf, b: mp.mpf, fn: Callable[[mp.mpf], mp.mpf]) -> mp.mpf:
        breaks = [y_min, -mp.pi / 4, mp.mpf("0"), mp.pi / 4, y_max]
        points = [a] + [point for point in breaks[1:-1] if a < point < b] + [b]
        total = mp.mpf("0")
        for left, right in itertools.pairwise(points):
            total += mp.quad(fn, [left, right])
        return total

    norm_integral = quad_between(y_min, y_max, weight)
    norm_const = 1 / (ss * norm_integral)

    def pdf(x: mp.mpf) -> mp.mpf:
        z = (mp.mpf(x) - ll) / ss
        return norm_const * (1 + z**2) ** (-mm) * mp.e ** (-nn * mp.atan(z))

    def cdf(x: mp.mpf) -> mp.mpf:
        y = mp.atan((mp.mpf(x) - ll) / ss)
        return quad_between(y_min, y, weight) / norm_integral

    def ppf(q: mp.mpf) -> mp.mpf:
        left = ll - ss
        right = ll + ss
        while cdf(left) > q:
            left = ll - 2 * (ll - left)
        while cdf(right) < q:
            right = ll + 2 * (right - ll)
        return _bisect_ppf(cdf, mp.mpf(q), left, right, steps=180)

    raw = tuple(
        quad_between(
            y_min, y_max, lambda y, power=power: (ll + ss * mp.tan(y)) ** power * weight(y)
        )
        / norm_integral
        for power in range(5)
    )
    moments = _central_moments_from_raw(raw)  # type: ignore[arg-type]

    return HighPrecisionOracleCase(
        name=name,
        pearson_type="IV",
        dist_factory=lambda: TypeIV(m, nu, loc=loc, scale=scale),
        pdf=pdf,
        cdf=cdf,
        ppf=ppf,
        moments=moments,
        cdf_points=(loc - scale, loc, loc + scale),
    )


HIGH_PRECISION_CASES: tuple[HighPrecisionOracleCase, ...] = (
    typeiv_case("Type IV skewed heavy tail", m=4.0, nu=0.5, loc=0.25, scale=1.5),
    typeiv_case("Type IV near-fourth-moment tail", m=2.75, nu=-1.25, loc=-0.5, scale=0.75),
    inverse_gamma_case("Type V inverse gamma", m=8.0, beta=2.0, loc=0.25),
    beta_prime_case("Type VI beta prime", m=3.0, n=6.0, theta=2.0, loc=-1.0),
    beta_prime_case("Type VI near-fourth-moment tail", m=2.5, n=4.5, theta=1.25, loc=0.5),
    beta_family_case(
        "Type VIII U-shaped beta",
        pearson_type="VIII",
        a=0.95,
        b=0.95,
        loc=-2.0,
        scale=4.0,
        dist_factory=lambda: TypeVIII(0.95, loc=0.0, scale=2.0),
    ),
    beta_family_case(
        "Type VIII severe endpoint singular beta",
        pearson_type="VIII",
        a=0.12,
        b=0.12,
        loc=-1.5,
        scale=3.0,
        dist_factory=lambda: TypeVIII(0.12, loc=0.0, scale=1.5),
    ),
    beta_family_case(
        "Type XII asymmetric beta",
        pearson_type="XII",
        a=3.0,
        b=4.0,
        loc=-1.0,
        scale=2.0,
        dist_factory=lambda: TypeXII(3.0, 4.0, loc=0.0, scale=1.0),
    ),
    beta_family_case(
        "Type I shifted beta",
        pearson_type="I",
        a=0.7,
        b=2.5,
        loc=-1.0,
        scale=3.0,
        dist_factory=lambda: TypeI(0.7, 2.5, loc=-1.0, scale=3.0),
    ),
    beta_family_case(
        "Type I both-endpoint singular beta",
        pearson_type="I",
        a=0.15,
        b=0.20,
        loc=-3.0,
        scale=7.0,
        dist_factory=lambda: TypeI(0.15, 0.20, loc=-3.0, scale=7.0),
    ),
    beta_family_case(
        "Type II symmetric beta",
        pearson_type="II",
        a=1.05,
        b=1.05,
        loc=-2.0,
        scale=4.0,
        dist_factory=lambda: TypeII(0.05, 2.0),
    ),
    beta_family_case(
        "Type IX one-sided beta",
        pearson_type="IX",
        a=1.0,
        b=0.05,
        loc=-1.0,
        scale=2.0,
        dist_factory=lambda: TypeIX(0.05, loc=1.0, scale=2.0),
    ),
    beta_family_case(
        "Type IX shifted upper endpoint singular beta",
        pearson_type="IX",
        a=1.0,
        b=0.15,
        loc=2.0,
        scale=4.0,
        dist_factory=lambda: TypeIX(0.15, loc=6.0, scale=4.0),
    ),
    beta_family_case(
        "Type XII asymmetric endpoint singular beta",
        pearson_type="XII",
        a=0.20,
        b=0.35,
        loc=-2.0,
        scale=6.0,
        dist_factory=lambda: TypeXII(0.20, 0.35, loc=1.0, scale=3.0),
    ),
)
