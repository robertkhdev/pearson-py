"""Public reference cases generated from independently authored Python formulas.

Shape/location/scale grids below are authored here. Standard-family targets
come from scipy.stats. Type IV targets use a closed complex-gamma density and
independent mpmath tangent-coordinate integration/analytic moment recurrence.
The production constructor is used only to create the object under test.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Any

import mpmath as mp
import numpy as np
from scipy import stats

from pearson_py import PearsonType, get_dist

LOCATIONS = (-1.375, 0.625)
SCALES = (0.75, 1.625)
PROBABILITIES = (0.003, 0.025, 0.2, 0.5, 0.8, 0.975, 0.997)


@dataclass(frozen=True)
class AnalyticTypeIV:
    """Independent Type IV law using only explicit formulas and mpmath."""

    m: float
    nu: float
    loc: float
    scale: float

    def _log_constant(self):
        m, nu, scale = (mp.mpf(str(value)) for value in (self.m, self.nu, self.scale))
        return (
            (2 * m - 2) * mp.log(2)
            + 2 * mp.re(mp.loggamma(m + 0.5j * nu))
            - mp.log(mp.pi)
            - mp.log(scale)
            - mp.loggamma(2 * m - 1)
        )

    def pdf(self, values):
        def one(value):
            with mp.workdps(70):
                m, nu, loc, scale, x = (
                    mp.mpf(str(number))
                    for number in (self.m, self.nu, self.loc, self.scale, float(value))
                )
                z = (x - loc) / scale
                return float(mp.exp(self._log_constant() - m * mp.log1p(z * z) - nu * mp.atan(z)))

        result = np.array([one(value) for value in np.asarray(values).ravel()]).reshape(
            np.shape(values)
        )
        return result.item() if result.shape == () else result

    def cdf(self, values):
        def one(value):
            with mp.workdps(70):
                m, nu, loc, scale, x = (
                    mp.mpf(str(number))
                    for number in (self.m, self.nu, self.loc, self.scale, float(value))
                )
                angle = mp.atan((x - loc) / scale)
                constant = self._log_constant() + mp.log(scale)

                def integrand(theta):
                    return mp.exp(constant + (2 * m - 2) * mp.log(mp.cos(theta)) - nu * theta)

                mode = mp.atan(-nu / (2 * m - 2))
                boundaries = [
                    -mp.pi / 2,
                    *sorted(
                        {
                            point
                            for point in (-mp.pi / 4, mp.mpf(0), mp.pi / 4, mode)
                            if -mp.pi / 2 < point < angle
                        }
                    ),
                    angle,
                ]
                return float(mp.quad(integrand, boundaries))

        result = np.array([one(value) for value in np.asarray(values).ravel()]).reshape(
            np.shape(values)
        )
        return result.item() if result.shape == () else result

    @cached_property
    def moments(self):
        with mp.workdps(70):
            m, nu, loc, scale = (
                mp.mpf(str(value)) for value in (self.m, self.nu, self.loc, self.scale)
            )
            raw = [mp.mpf(1)]
            for order in range(1, 5):
                previous = (order - 1) * raw[order - 2] if order >= 2 else mp.mpf(0)
                raw.append((previous - nu * raw[order - 1]) / (2 * m - order - 1))
            mean = raw[1]
            variance = raw[2] - mean**2
            skew = (raw[3] - 3 * mean * raw[2] + 2 * mean**3) / variance ** mp.mpf("1.5")
            kurt = (raw[4] - 4 * mean * raw[3] + 6 * mean**2 * raw[2] - 3 * mean**4) / variance**2
            return tuple(map(float, (loc + scale * mean, scale**2 * variance, skew, kurt)))

    def stats(self, *, moments="mvsk"):
        mean, variance, skew, kurt = self.moments
        values = dict(m=mean, v=variance, s=skew, k=kurt - 3)
        answer = tuple(values[key] for key in moments)
        return answer[0] if len(answer) == 1 else answer

    def support(self):
        return -math.inf, math.inf


@dataclass(frozen=True)
class PythonReferenceCase:
    name: str
    kind: PearsonType
    parameters: dict[str, float]
    reference: Any
    provenance: str

    def distribution(self):
        return get_dist(self.kind, **self.parameters)

    @cached_property
    def target_moments(self):
        mean, variance, skew, excess = self.reference.stats(moments="mvsk")
        return tuple(map(float, (mean, variance, skew, excess + 3)))


def _case(kind, parameters, reference, index):
    return PythonReferenceCase(
        f"python_{kind.name}_{index:02d}",
        kind,
        parameters,
        reference,
        "scipy.stats analytic standard-family formulas; parameters authored in public_reference_cases.py",
    )


@lru_cache(maxsize=1)
def public_reference_cases():
    """Return the fixed source-defined grid, without external-file access."""
    cases = []
    for index, (shape_index, loc, scale) in enumerate(
        itertools.product(range(2), LOCATIONS, SCALES)
    ):
        a, b = ((2.25, 3.75), (0.625, 1.875))[shape_index]
        # Normal/exponential have no shape parameter; use distinct physical
        # scales for the second grid variant rather than duplicating a law.
        unshaped_scale = scale * (1 + shape_index / 2)
        cases.append(
            _case(
                PearsonType.NORMAL,
                dict(loc=loc, scale=unshaped_scale),
                stats.norm(loc=loc, scale=unshaped_scale),
                index,
            )
        )
        cases.append(
            _case(
                PearsonType.I,
                dict(a=a, b=b, loc=loc, scale=scale),
                stats.beta(a, b, loc=loc, scale=scale),
                index,
            )
        )
        m = (0.375, 2.625)[shape_index]
        cases.append(
            _case(
                PearsonType.II,
                dict(m=m, a=scale, loc=loc),
                stats.beta(m + 1, m + 1, loc=loc - scale, scale=2 * scale),
                index,
            )
        )
        k = (1.75, 6.25)[shape_index]
        cases.append(
            _case(
                PearsonType.III,
                dict(k=k, theta=scale, loc=loc),
                stats.gamma(k, loc=loc, scale=scale),
                index,
            )
        )
        m = (5.375, 9.625)[shape_index]
        cases.append(
            _case(
                PearsonType.V,
                dict(m=m, beta=scale, loc=loc),
                stats.invgamma(m, loc=loc, scale=scale),
                index,
            )
        )
        m, n = ((1.875, 6.375), (4.125, 9.625))[shape_index]
        cases.append(
            _case(
                PearsonType.VI,
                dict(m=m, n=n, theta=scale, loc=loc),
                stats.betaprime(m, n, loc=loc, scale=scale),
                index,
            )
        )
        degrees = (5.375, 11.625)[shape_index]
        cases.append(
            _case(
                PearsonType.VII,
                dict(nu=degrees, loc=loc, scale=scale),
                stats.t(degrees, loc=loc, scale=scale),
                index,
            )
        )
        m = (0.375, 0.8125)[shape_index]
        cases.append(
            _case(
                PearsonType.VIII,
                dict(m=m, a=scale, loc=loc),
                stats.beta(m, m, loc=loc - scale, scale=2 * scale),
                index,
            )
        )
        m = (0.4375, 0.6875)[shape_index]
        cases.append(
            _case(
                PearsonType.IX,
                dict(m=m, a=scale, loc=loc),
                stats.beta(1, m, loc=loc - scale, scale=scale),
                index,
            )
        )
        cases.append(
            _case(
                PearsonType.X,
                dict(theta=unshaped_scale, loc=loc),
                stats.expon(loc=loc, scale=unshaped_scale),
                index,
            )
        )
        m = (5.625, 10.375)[shape_index]
        cases.append(
            _case(
                PearsonType.XI,
                dict(m=m, b=scale, loc=loc),
                stats.lomax(m, loc=loc, scale=scale),
                index,
            )
        )
        m, n = ((1.625, 2.875), (3.375, 5.125))[shape_index]
        cases.append(
            _case(
                PearsonType.XII,
                dict(m=m, n=n, lambda_=loc, sigma=scale),
                stats.beta(m, n, loc=loc - scale, scale=2 * scale),
                index,
            )
        )
    for index, (m, nu, loc, scale) in enumerate(
        itertools.product((2.875, 4.375), (-17.25, 23.75), LOCATIONS[:1], SCALES)
    ):
        reference = AnalyticTypeIV(m, nu, loc, scale)
        cases.append(
            PythonReferenceCase(
                f"python_IV_{index:02d}",
                PearsonType.IV,
                dict(m=m, nu=nu, loc=loc, scale=scale),
                reference,
                "Closed complex-gamma normalization; mpmath70-digit tangent-coordinate CDF and analytic moment recurrence; parameters authored in public_reference_cases.py",
            )
        )
    return tuple(cases)


def reference_raw_moments(case, maximum=12):
    """Independent unit-law formulas followed by a high-precision affine shift.

    Use the reference parameterization, never the production shape mapping.
    A nonfinite entry denotes a divergent or undefined integral.
    """
    with mp.workdps(80):
        ref = case.reference
        if isinstance(ref, AnalyticTypeIV):
            loc, scale, m, nu = map(mp.mpf, (ref.loc, ref.scale, ref.m, ref.nu))
            family, shapes, limit = "IV", (), 2 * m - 1
        else:
            loc, scale = mp.mpf(ref.kwds["loc"]), mp.mpf(ref.kwds["scale"])
            shapes = tuple(map(mp.mpf, ref.args))
            family = ref.dist.name
            limit = shapes[-1] if family in {"invgamma", "betaprime", "lomax", "t"} else mp.inf

        unit = [mp.mpf(1)]
        result = [1.0]
        for n in range(1, maximum + 1):
            if n >= limit:
                result.append(math.nan if family in {"IV", "t"} and n % 2 else math.inf)
                continue
            if family == "norm":
                value = 0 if n % 2 else mp.fac2(n - 1)
            elif family == "beta":
                value = mp.rf(shapes[0], n) / mp.rf(sum(shapes), n)
            elif family in {"gamma", "expon"}:
                value = mp.rf(shapes[0] if shapes else 1, n)
            elif family == "invgamma":
                value = mp.gamma(limit - n) / mp.gamma(limit)
            elif family in {"betaprime", "lomax"}:
                alpha = shapes[0] if family == "betaprime" else 1
                value = mp.beta(alpha + n, limit - n) / mp.beta(alpha, limit)
            elif family == "t":
                value = (
                    0
                    if n % 2
                    else limit ** (n // 2)
                    * mp.beta((n + 1) / 2, (limit - n) / 2)
                    / mp.beta(0.5, limit / 2)
                )
            elif family == "IV":
                previous = (n - 1) * unit[n - 2] if n > 1 else 0
                value = (previous - nu * unit[n - 1]) / (limit - n)
            else:
                raise ValueError(f"Missing independent raw moment formula for {family}")
            unit.append(value)
            result.append(
                float(
                    mp.fsum(
                        mp.binomial(n, j) * loc ** (n - j) * scale**j * u
                        for j, u in enumerate(unit)
                    )
                )
            )
        return result


def reference_tail_points(case):
    """Physical points and direct CDF (left), SF (right) without a production inverse."""
    ref = case.reference
    if isinstance(ref, AnalyticTypeIV):
        reflected = AnalyticTypeIV(ref.m, -ref.nu, -ref.loc, ref.scale)
        left, right = ref.loc - 12 * ref.scale, ref.loc + 12 * ref.scale
        return (left, ref.cdf(left)), (right, reflected.cdf(-right))

    with mp.workdps(80):
        family = ref.dist.name
        shapes = tuple(map(mp.mpf, ref.args))
        loc, scale = ref.kwds["loc"], ref.kwds["scale"]
        # The probe locations and affine parameters are dyadic to avoid
        # attributing any rounding of the input to the method under test.
        if family == "norm":
            lo, hi = -8, 8
            lower = upper = mp.erfc(8 / mp.sqrt(2)) / 2
        elif family == "t":
            lo, hi = -64, 64
            nu = shapes[0]
            lower = upper = mp.betainc(nu / 2, 0.5, 0, nu / (nu + hi**2), regularized=True) / 2
        elif family == "beta":
            lo, hi = 2**-16, 1 - 2**-16
            a, b = shapes
            lower = mp.betainc(a, b, 0, lo, regularized=True)
            upper = mp.betainc(b, a, 0, 1 - hi, regularized=True)
        elif family in {"gamma", "expon"}:
            lo, hi = 2**-12, 36
            a = shapes[0] if shapes else 1
            lower = mp.gammainc(a, 0, lo, regularized=True)
            upper = mp.gammainc(a, hi, mp.inf, regularized=True)
        elif family == "invgamma":
            lo, hi = 2**-6, 128
            lower = mp.gammainc(shapes[0], 1 / lo, mp.inf, regularized=True)
            upper = mp.gammainc(shapes[0], 0, 1 / hi, regularized=True)
        elif family in {"betaprime", "lomax"}:
            lo, hi = 2**-12, 128
            a = shapes[0] if family == "betaprime" else 1
            b = shapes[-1]
            lower = mp.betainc(a, b, 0, mp.mpf(lo) / (1 + lo), regularized=True)
            upper = mp.betainc(b, a, 0, mp.mpf(1) / (1 + hi), regularized=True)
        else:
            raise ValueError(f"Missing direct tail formula for {family}")
        return (loc + scale * lo, float(lower)), (loc + scale * hi, float(upper))
