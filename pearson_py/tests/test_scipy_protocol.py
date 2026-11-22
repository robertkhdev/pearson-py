"""SciPy protocol compliance for generated Pearson distributions."""

from __future__ import annotations

import numpy as np
import pytest
import scipy
from scipy.stats import rv_continuous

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

pytestmark = pytest.mark.protocol


def _scipy_minor_version() -> tuple[int, int]:
    parts = scipy.__version__.split("+")[0].split(".")
    return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0


DIST_PARAMS = [
    (Normal, {}, "Normal"),
    (TypeI, {"a": 2.0, "b": 2.0}, "TypeI"),
    (TypeII, {"m": 2.0, "a": 1.0}, "TypeII"),
    (TypeIII, {"k": 2.0}, "TypeIII"),
    (TypeIV, {"m": 2.5, "nu": 0.1}, "TypeIV"),
    (TypeV, {"m": 5.0}, "TypeV"),
    (TypeVI, {"m": 3.0, "n": 6.0}, "TypeVI"),
    (TypeVII, {"nu": 5.0}, "TypeVII"),
    (TypeVIII, {"m": 0.5}, "TypeVIII"),
    (TypeIX, {"m": 0.5}, "TypeIX"),
    (TypeX, {"theta": 1.0}, "TypeX"),
    (TypeXI, {"m": 5.0}, "TypeXI"),
    (TypeXII, {"m": 2.0, "n": 2.0}, "TypeXII"),
]

Q_GRID = np.array([0.1, 0.25, 0.5, 0.75, 0.9])


def _interior_grid(dist) -> np.ndarray:
    lower, upper = dist.support()
    if np.isfinite(lower) and np.isfinite(upper):
        return np.asarray(dist.ppf(Q_GRID), dtype=float)
    mean, var = dist.stats(moments="mv")
    scale = float(np.sqrt(var)) if np.isfinite(var) and var > 0 else 1.0
    return np.asarray([mean - scale, mean, mean + scale], dtype=float)


@pytest.mark.parametrize("dist_cls, params, name", DIST_PARAMS)
def test_instantiation_exposes_scipy_like_frozen_methods(dist_cls, params, name):
    dist = dist_cls(**params)

    assert isinstance(getattr(dist, "dist", dist), rv_continuous) or hasattr(dist, "pdf"), name
    for method in ("pdf", "logpdf", "cdf", "sf", "ppf", "isf", "rvs", "stats", "support"):
        assert hasattr(dist, method), f"{name} missing {method}"


@pytest.mark.parametrize("dist_cls, params, name", DIST_PARAMS)
def test_scalar_and_vector_method_shapes_are_scipy_compatible(dist_cls, params, name):
    dist = dist_cls(**params)
    x = _interior_grid(dist)
    q = np.array([0.2, 0.5, 0.8])

    for method_name, values in (
        ("pdf", x),
        ("logpdf", x),
        ("cdf", x),
        ("sf", x),
        ("ppf", q),
        ("isf", q),
    ):
        method = getattr(dist, method_name)
        vector = np.asarray(method(values))
        scalar = np.asarray(method(float(values[1])))

        assert vector.shape == values.shape, f"{name} {method_name} vector shape"
        assert scalar.shape == (), f"{name} {method_name} scalar shape"
        if method_name == "logpdf":
            assert not np.any(np.isnan(vector)), f"{name} {method_name} NaN vector"
        else:
            assert np.all(np.isfinite(vector)), f"{name} {method_name} non-finite vector"


@pytest.mark.parametrize("dist_cls, params, name", DIST_PARAMS)
def test_support_stats_and_seeded_sampling_contract(dist_cls, params, name):
    dist = dist_cls(**params)
    lower, upper = dist.support()
    stats = dist.stats(moments="mvsk")
    sample_a = np.asarray(dist.rvs(size=128, random_state=42), dtype=float)
    sample_b = np.asarray(dist.rvs(size=128, random_state=42), dtype=float)

    assert len(stats) == 4, name
    assert np.all(np.isfinite(stats[:2])), name
    assert sample_a.shape == (128,), name
    assert np.all(np.isfinite(sample_a)), name
    assert np.allclose(sample_a, sample_b), name
    assert np.all(sample_a >= lower), name
    assert np.all(sample_a <= upper), name


@pytest.mark.parametrize("dist_cls, params, name", DIST_PARAMS)
def test_cdf_sf_and_quantile_roundtrips(dist_cls, params, name):
    dist = dist_cls(**params)
    x = np.asarray(dist.ppf(Q_GRID), dtype=float)
    finite = np.isfinite(x)

    assert np.allclose(dist.cdf(x[finite]), Q_GRID[finite], atol=1e-8, rtol=1e-8), name
    assert np.allclose(dist.sf(x[finite]) + dist.cdf(x[finite]), 1.0, atol=1e-10), name
    assert np.allclose(dist.isf(Q_GRID), dist.ppf(1.0 - Q_GRID), atol=1e-8, rtol=1e-8), name


def test_type4_shape_parameter_broadcasting_on_frozen_adapter():
    m = np.array([2.5, 3.5])
    nu = np.array([0.0, 0.0])
    x = np.array([0.0, 0.0])
    q = np.array([0.5, 0.5])

    frozen = TypeIV(m, nu)

    np.testing.assert_allclose(TypeIV.pdf(x, m, nu), frozen.pdf(x), rtol=1e-12)
    np.testing.assert_allclose(frozen.cdf(x), q, atol=1e-12)
    mean, var = frozen.stats(moments="mv")
    assert mean.shape == m.shape
    assert var.shape == m.shape
    assert np.all(np.isfinite(frozen.ppf(q)))


@pytest.mark.parametrize(
    "dist_cls,args,match",
    [
        (TypeII, (-1.0, 1.0), "positive"),
        (TypeIV, (0.5, 0.0), "> 0.5"),
        (TypeXII, (-1.0, 2.0), "positive"),
    ],
)
def test_invalid_shape_parameters_raise_on_evaluation(dist_cls, args, match):
    with pytest.raises(ValueError, match=match):
        dist = dist_cls(*args)
        dist.pdf(0.0)
