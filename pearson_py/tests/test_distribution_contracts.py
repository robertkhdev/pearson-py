"""Generic public-contract checks for Pearson distribution objects."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pytest

from pearson_py import from_moments
from pearson_py.distributions import (
    Normal,
    TypeI,
    TypeII,
    TypeIII,
    TypeIV,
    TypeIX,
    TypeV,
    TypeVI,
    TypeVII,
    TypeVIII,
    TypeX,
    TypeXI,
    TypeXII,
)

pytestmark = pytest.mark.core

Q_GRID = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])


@dataclass(frozen=True)
class DistributionCase:
    name: str
    dist: object


CASES = [
    DistributionCase("Normal", Normal(loc=0.5, scale=1.25)),
    DistributionCase("TypeI", TypeI(2.5, 3.5, loc=-1.0, scale=4.0)),
    DistributionCase("TypeII", TypeII(2.5, 3.0, loc=0.25)),
    DistributionCase("TypeIII", TypeIII(4.0, loc=-2.0, scale=1.5)),
    DistributionCase("TypeIV", TypeIV(3.0, 0.5)),
    DistributionCase("TypeV", TypeV(5.0, loc=0.0, scale=2.0)),
    DistributionCase("TypeVI", TypeVI(3.0, 4.0, loc=-1.0, scale=2.0)),
    DistributionCase("TypeVII", TypeVII(8.0, loc=0.25, scale=1.5)),
    DistributionCase("TypeVIII", TypeVIII(0.75, loc=0.5, scale=2.0)),
    DistributionCase("TypeIX", TypeIX(0.5, loc=0.0, scale=2.0)),
    DistributionCase("TypeX", TypeX(1.5, loc=-0.5)),
    DistributionCase("TypeXI", TypeXI(5.0, loc=-1.0, scale=2.0)),
    DistributionCase("TypeXII", TypeXII(3.0, 4.0, loc=0.0, scale=1.0)),
]


def _case_ids(cases: list[DistributionCase]) -> list[str]:
    return [case.name for case in cases]


@pytest.mark.parametrize("case", CASES, ids=_case_ids(CASES))
def test_distribution_contract_cdf_ppf_pdf_and_tail_methods(case: DistributionCase) -> None:
    dist = case.dist
    lower, upper = dist.support()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = np.asarray(dist.ppf(Q_GRID), dtype=float)
        cdf = np.asarray(dist.cdf(x), dtype=float)
        pdf = np.asarray(dist.pdf(x), dtype=float)
        sf = np.asarray(dist.sf(x), dtype=float)
        isf = np.asarray(dist.isf(Q_GRID), dtype=float)
        logpdf = np.asarray(dist.logpdf(x), dtype=float)

    assert x.shape == Q_GRID.shape
    assert np.all(np.isfinite(x)), case.name
    assert np.all(np.diff(x) >= -1.0e-12), case.name
    assert np.all(np.isfinite(cdf)), case.name
    assert np.all(np.diff(cdf) >= -1.0e-12), case.name
    assert np.allclose(cdf, Q_GRID, atol=1.0e-8, rtol=1.0e-8), case.name

    assert np.all(np.isfinite(pdf)), case.name
    assert np.all(pdf >= 0.0), case.name
    assert np.allclose(cdf + sf, 1.0, atol=1.0e-10, rtol=1.0e-10), case.name
    assert np.allclose(dist.cdf(isf), 1.0 - Q_GRID, atol=1.0e-8, rtol=1.0e-8), case.name
    assert np.allclose(np.exp(logpdf), pdf, atol=1.0e-12, rtol=1.0e-10), case.name

    ppf_zero = float(dist.ppf(0.0))
    ppf_one = float(dist.ppf(1.0))
    if np.isfinite(lower):
        assert np.isclose(ppf_zero, lower, atol=1.0e-12, rtol=1.0e-12), case.name
        assert np.isclose(float(dist.cdf(lower)), 0.0, atol=1.0e-12), case.name
    else:
        assert np.isneginf(ppf_zero), case.name
    if np.isfinite(upper):
        assert np.isclose(ppf_one, upper, atol=1.0e-12, rtol=1.0e-12), case.name
        assert np.isclose(float(dist.cdf(upper)), 1.0, atol=1.0e-12), case.name
    else:
        assert np.isposinf(ppf_one), case.name


@pytest.mark.parametrize("case", CASES, ids=_case_ids(CASES))
def test_distribution_contract_vectorization_and_scalar_returns(case: DistributionCase) -> None:
    dist = case.dist
    x = np.asarray(dist.ppf(np.array([0.2, 0.5, 0.8])), dtype=float)

    assert np.asarray(dist.pdf(x)).shape == x.shape
    assert np.asarray(dist.cdf(x)).shape == x.shape
    assert np.asarray(dist.ppf(np.array([0.2, 0.5, 0.8]))).shape == x.shape
    assert np.asarray(dist.sf(x)).shape == x.shape
    assert np.asarray(dist.isf(np.array([0.2, 0.5, 0.8]))).shape == x.shape

    assert np.asarray(dist.pdf(float(x[1]))).shape == ()
    assert np.asarray(dist.cdf(float(x[1]))).shape == ()
    assert np.asarray(dist.ppf(0.5)).shape == ()


@pytest.mark.stochastic
@pytest.mark.parametrize("case", CASES, ids=_case_ids(CASES))
def test_distribution_contract_seeded_sampling_is_reproducible_and_in_support(
    case: DistributionCase,
) -> None:
    dist = case.dist
    lower, upper = dist.support()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sample_a = np.asarray(dist.rvs(size=128, random_state=8675309), dtype=float)
        sample_b = np.asarray(dist.rvs(size=128, random_state=8675309), dtype=float)

    assert sample_a.shape == (128,)
    assert np.all(np.isfinite(sample_a)), case.name
    assert np.allclose(sample_a, sample_b), case.name
    assert np.all(sample_a >= lower), case.name
    assert np.all(sample_a <= upper), case.name


FROM_MOMENTS_EDGE_CASES = [
    ("Normal", (0.0, 1.0, 0.0, 3.0)),
    ("TypeI", (1.0, 1.0, math.sqrt(0.5), 2.0)),
    ("TypeII", (-0.5, 3.0, 0.0, 2.5)),
    ("TypeIV", (0.25, 4.0, 2.0, 15.0)),
    ("TypeVI", (-0.25, 1.5, 2.0, 10.0)),
    ("TypeVIII", (1.5, 2.0, 0.0, 1.5)),
]


def _assert_ppf_isf_edge_semantics(dist, name: str) -> None:
    """SciPy edge contract: q outside [0, 1] or NaN -> NaN; 0/1 -> support."""
    lower, upper = dist.support()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for bad_q in (-0.1, 1.1, math.nan):
            assert np.isnan(float(dist.ppf(bad_q))), f"{name}: ppf({bad_q})"
            assert np.isnan(float(dist.isf(bad_q))), f"{name}: isf({bad_q})"

        assert np.isclose(float(dist.isf(0.0)), upper, atol=1.0e-12, rtol=1.0e-12) or (
            np.isposinf(upper) and np.isposinf(float(dist.isf(0.0)))
        ), name
        assert np.isclose(float(dist.isf(1.0)), lower, atol=1.0e-12, rtol=1.0e-12) or (
            np.isneginf(lower) and np.isneginf(float(dist.isf(1.0)))
        ), name


@pytest.mark.parametrize("case", CASES, ids=_case_ids(CASES))
def test_frozen_distribution_ppf_isf_edge_semantics(case: DistributionCase) -> None:
    _assert_ppf_isf_edge_semantics(case.dist, case.name)


@pytest.mark.parametrize(
    "name,moments",
    FROM_MOMENTS_EDGE_CASES,
    ids=[name for name, _ in FROM_MOMENTS_EDGE_CASES],
)
def test_from_moments_ppf_isf_edge_semantics(name: str, moments: tuple) -> None:
    _assert_ppf_isf_edge_semantics(from_moments(*moments), name)
