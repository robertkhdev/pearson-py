"""Interior log/probability consistency alongside independent far-tail regressions.

Production adapters delegate to spec logarithms and direct tails. This suite
checks interior consistency; test_prepublication_regressions.py separately
checks tail accuracy against independent standard-family implementations.
"""

from __future__ import annotations

import warnings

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

Q_INTERIOR = np.array([0.05, 0.2, 0.5, 0.8, 0.95])

FROZEN_CASES = [
    ("Normal", Normal(loc=0.5, scale=1.25)),
    ("TypeI", TypeI(2.5, 3.5, loc=-1.0, scale=4.0)),
    ("TypeII", TypeII(2.5, 3.0, loc=0.25)),
    ("TypeIII", TypeIII(4.0, loc=-2.0, scale=1.5)),
    ("TypeIV", TypeIV(3.0, 0.5)),
    ("TypeV", TypeV(5.0, loc=0.0, scale=2.0)),
    ("TypeVI", TypeVI(3.0, 4.0, loc=-1.0, scale=2.0)),
    ("TypeVII", TypeVII(8.0, loc=0.25, scale=1.5)),
    ("TypeVIII", TypeVIII(0.75, loc=0.5, scale=2.0)),
    ("TypeIX", TypeIX(0.5, loc=0.0, scale=2.0)),
    ("TypeX", TypeX(1.5, loc=-0.5)),
    ("TypeXI", TypeXI(5.0, loc=-1.0, scale=2.0)),
    ("TypeXII", TypeXII(3.0, 4.0, loc=0.0, scale=1.0)),
]

FROM_MOMENTS_CASES = [
    ("Normal", (0.0, 1.0, 0.0, 3.0)),
    ("TypeI", (1.0, 1.0, 0.7, 2.2)),
    ("TypeIII", (2.0, 1.0, 1.0, 4.5)),
    ("TypeIV", (0.25, 4.0, 2.0, 15.0)),
    ("TypeVI", (-0.25, 1.5, 2.0, 10.0)),
    ("TypeVII", (0.0, 2.0, 0.0, 4.5)),
]


def _interior_grid(dist) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = np.asarray(dist.ppf(Q_INTERIOR), dtype=float)
    return x[np.isfinite(x)]


def _assert_log_consistency(dist, name: str) -> None:
    x = _interior_grid(dist)
    assert x.size > 0, name

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pdf = np.asarray(dist.pdf(x), dtype=float)
        logpdf = np.asarray(dist.logpdf(x), dtype=float)
        cdf = np.asarray(dist.cdf(x), dtype=float)
        logcdf = np.asarray(dist.logcdf(x), dtype=float)
        sf = np.asarray(dist.sf(x), dtype=float)
        logsf = np.asarray(dist.logsf(x), dtype=float)

    np.testing.assert_allclose(np.exp(logpdf), pdf, rtol=1.0e-10, atol=1.0e-300, err_msg=name)

    positive_cdf = cdf > 0.0
    np.testing.assert_allclose(
        logcdf[positive_cdf], np.log(cdf[positive_cdf]), rtol=1.0e-9, atol=1.0e-12, err_msg=name
    )

    positive_sf = sf > 0.0
    np.testing.assert_allclose(
        logsf[positive_sf], np.log(sf[positive_sf]), rtol=1.0e-9, atol=1.0e-12, err_msg=name
    )


@pytest.mark.parametrize("name,dist", FROZEN_CASES, ids=[name for name, _ in FROZEN_CASES])
def test_frozen_distribution_log_methods_are_consistent(name: str, dist) -> None:
    _assert_log_consistency(dist, name)


@pytest.mark.parametrize(
    "name,moments", FROM_MOMENTS_CASES, ids=[name for name, _ in FROM_MOMENTS_CASES]
)
def test_from_moments_log_methods_are_consistent(name: str, moments: tuple) -> None:
    _assert_log_consistency(from_moments(*moments), name)
