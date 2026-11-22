"""Reference checks against scipy.stats for Pearson standard-family cases."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from scipy import stats

from pearson_py.distributions import (
    Normal,
    TypeI,
    TypeII,
    TypeIII,
    TypeIX,
    TypeV,
    TypeVI,
    TypeVII,
    TypeX,
    TypeXI,
    TypeXII,
)

pytestmark = [pytest.mark.core, pytest.mark.reference]

Q_GRID = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])


@dataclass(frozen=True)
class ReferenceCase:
    name: str
    pearson: object
    scipy: object


REFERENCE_CASES = [
    ReferenceCase("Normal", Normal(loc=0.5, scale=1.25), stats.norm(loc=0.5, scale=1.25)),
    ReferenceCase(
        "TypeI",
        TypeI(2.5, 3.5, loc=-1.0, scale=4.0),
        stats.beta(2.5, 3.5, loc=-1.0, scale=4.0),
    ),
    ReferenceCase(
        "TypeII",
        TypeII(2.5, 3.0, loc=0.25),
        stats.beta(3.5, 3.5, loc=0.25 - 3.0, scale=6.0),
    ),
    ReferenceCase(
        "TypeIII",
        TypeIII(4.0, loc=-2.0, scale=1.5),
        stats.gamma(4.0, loc=-2.0, scale=1.5),
    ),
    ReferenceCase(
        "TypeV",
        TypeV(6.0, loc=0.25, scale=2.0),
        stats.invgamma(6.0, loc=0.25, scale=2.0),
    ),
    ReferenceCase(
        "TypeVI",
        TypeVI(3.0, 6.0, loc=-1.0, scale=2.0),
        stats.betaprime(3.0, 6.0, loc=-1.0, scale=2.0),
    ),
    ReferenceCase(
        "TypeVII",
        TypeVII(9.0, loc=0.25, scale=1.5),
        stats.t(9.0, loc=0.25, scale=1.5),
    ),
    ReferenceCase(
        "TypeIX",
        TypeIX(0.5, loc=0.0, scale=2.0),
        stats.beta(1.0, 0.5, loc=-2.0, scale=2.0),
    ),
    ReferenceCase(
        "TypeX",
        TypeX(1.5, loc=-0.5),
        stats.expon(loc=-0.5, scale=1.5),
    ),
    ReferenceCase(
        "TypeXI",
        TypeXI(6.0, loc=-1.0, scale=2.0),
        stats.lomax(6.0, loc=-1.0, scale=2.0),
    ),
    ReferenceCase(
        "TypeXII",
        TypeXII(3.0, 4.0, loc=0.0, scale=1.0),
        stats.beta(3.0, 4.0, loc=-1.0, scale=2.0),
    ),
]


def _case_ids(cases: list[ReferenceCase]) -> list[str]:
    return [case.name for case in cases]


@pytest.mark.parametrize("case", REFERENCE_CASES, ids=_case_ids(REFERENCE_CASES))
def test_standard_family_pdf_cdf_quantiles_match_scipy(case: ReferenceCase) -> None:
    pearson = case.pearson
    reference = case.scipy
    x = np.asarray(reference.ppf(Q_GRID), dtype=float)

    assert np.allclose(pearson.pdf(x), reference.pdf(x), atol=1.0e-12, rtol=1.0e-11), case.name
    assert np.allclose(pearson.cdf(x), reference.cdf(x), atol=1.0e-12, rtol=1.0e-11), case.name
    assert np.allclose(pearson.sf(x), reference.sf(x), atol=1.0e-12, rtol=1.0e-11), case.name
    assert np.allclose(pearson.ppf(Q_GRID), reference.ppf(Q_GRID), atol=1.0e-12, rtol=1.0e-11), (
        case.name
    )
    assert np.allclose(pearson.isf(Q_GRID), reference.isf(Q_GRID), atol=1.0e-12, rtol=1.0e-11), (
        case.name
    )


@pytest.mark.parametrize("case", REFERENCE_CASES, ids=_case_ids(REFERENCE_CASES))
def test_standard_family_moments_match_scipy(case: ReferenceCase) -> None:
    pearson_mean, pearson_var, pearson_skew, pearson_kurt = case.pearson.stats(moments="mvsk")
    scipy_mean, scipy_var, scipy_skew, scipy_excess_kurt = case.scipy.stats(moments="mvsk")

    assert np.isclose(pearson_mean, scipy_mean, atol=1.0e-12, rtol=1.0e-12), case.name
    assert np.isclose(pearson_var, scipy_var, atol=1.0e-12, rtol=1.0e-12), case.name
    assert np.isclose(pearson_skew, scipy_skew, atol=1.0e-12, rtol=1.0e-12), case.name
    assert np.isclose(pearson_kurt, scipy_excess_kurt, atol=1.0e-12, rtol=1.0e-12), case.name
