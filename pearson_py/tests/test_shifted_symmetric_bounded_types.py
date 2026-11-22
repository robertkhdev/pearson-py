from __future__ import annotations

import math

import numpy as np

from pearson_py import from_moments
from pearson_py.core._factory import PearsonType
from pearson_py.tests.pdf_moment_helpers import pearson_stats


def _moment_tuple(dist) -> tuple[float, float, float, float]:
    if hasattr(dist, "stats"):
        mean, var, skew, kurt = pearson_stats(dist)
        return float(mean), float(var), float(skew), float(kurt)

    variance = dist.var() if hasattr(dist, "var") else dist.variance()
    if hasattr(dist, "skewness"):
        skew = dist.skewness()
    else:
        skew = dist.skew()
    if hasattr(dist, "kurtosis"):
        kurt = dist.kurtosis()
    else:
        kurt = dist.kurt() + 3.0
    return float(dist.mean()), float(variance), float(skew), float(kurt)


def _median(dist) -> float:
    if hasattr(dist, "ppf"):
        return float(dist.ppf(0.5))
    return float(dist.icdf(0.5))


def test_type2_from_moments_supports_shifted_mean() -> None:
    dist = from_moments(1.0, 1.0, 0.0, 2.4)

    assert dist.kind == PearsonType.II
    lower, upper = dist.support()
    mean, var, skew, kurt = _moment_tuple(dist)

    assert np.isclose(mean, 1.0, atol=1e-8)
    assert np.isclose(var, 1.0, atol=1e-8)
    assert np.isclose(skew, 0.0, atol=1e-8)
    assert np.isclose(kurt, 2.4, atol=1e-8)
    assert np.isclose((lower + upper) / 2.0, 1.0, atol=1e-8)
    assert np.isclose(_median(dist), 1.0, atol=1e-8)


def test_type8_uniform_boundary_builds_successfully() -> None:
    dist = from_moments(1.0, 1.0, 0.0, 1.8)

    assert dist.kind == PearsonType.VIII
    lower, upper = dist.support()
    mean, var, skew, kurt = _moment_tuple(dist)

    assert np.isclose(mean, 1.0, atol=1e-8)
    assert np.isclose(var, 1.0, atol=1e-8)
    assert np.isclose(skew, 0.0, atol=1e-8)
    assert np.isclose(kurt, 1.8, atol=1e-8)
    assert np.isclose(lower, 1.0 - math.sqrt(3.0), atol=1e-8)
    assert np.isclose(upper, 1.0 + math.sqrt(3.0), atol=1e-8)
    assert np.isclose(_median(dist), 1.0, atol=1e-8)
