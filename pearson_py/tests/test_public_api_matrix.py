"""Public API branch coverage for constructors and fitting dispatch."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

import pearson_py.api as api
from pearson_py import PearsonType
from pearson_py.exceptions import UnsupportedTypeError

pytestmark = pytest.mark.core


GET_DIST_CASES = [
    (PearsonType.NORMAL, {"loc": 1.0, "scale": 2.0}),
    (PearsonType.I, {"a": 2.5, "b": 3.5, "loc": -1.0, "scale": 4.0}),
    (PearsonType.II, {"m": 2.5, "a": 3.0}),
    (PearsonType.III, {"k": 4.0, "theta": 1.5, "loc": -2.0}),
    (PearsonType.IV, {"m": 3.0, "nu": 0.5, "loc": 0.25, "scale": 1.5}),
    (PearsonType.V, {"m": 6.0, "beta": 2.0, "loc": 0.25}),
    (PearsonType.VI, {"m": 3.0, "n": 6.0, "theta": 2.0, "loc": -1.0}),
    (PearsonType.VII, {"nu": 9.0, "loc": 0.25, "scale": 1.5}),
    (PearsonType.VIII, {"m": 0.75, "a": 2.0}),
    (PearsonType.IX, {"m": 0.5, "a": 2.0, "loc": 0.25}),
    (PearsonType.X, {"theta": 1.5, "loc": -0.5}),
    (PearsonType.XI, {"m": 6.0, "b": 2.0, "loc": -1.0}),
    (PearsonType.XII, {"m": 3.0, "n": 4.0, "lambda_": 0.5, "sigma": 2.0}),
]


FROM_MOMENTS_CASES = [
    ((-2.0, 0.25, 0.0, 3.0), PearsonType.NORMAL),
    ((1.0, 1.0, math.sqrt(0.5), 2.0), PearsonType.I),
    ((-0.5, 3.0, 0.0, 2.5), PearsonType.II),
    ((-1.0, 2.5, 1.0, 4.5), PearsonType.III),
    ((0.25, 4.0, 2.0, 15.0), PearsonType.IV),
    ((0.4, 0.04, 8.0 / 3.0, 22.0), PearsonType.V),
    ((-0.25, 1.5, 2.0, 10.0), PearsonType.VI),
    ((2.0, 5.0, 0.0, 6.0), PearsonType.VII),
    ((1.5, 2.0, 0.0, 1.5), PearsonType.VIII),
    ((0.0, 1.0, 2.0, 9.0), PearsonType.X),
]


def _scipy_moments(reference):
    """Generate targets independently from explicitly named SciPy families."""
    mean, variance, skew, excess = reference.stats(moments="mvsk")
    return tuple(map(float, (mean, variance, skew, excess + 3)))


RARE_DISPATCH_CASES = [
    (PearsonType.IX, _scipy_moments(stats.beta(1, 0.5, loc=-2, scale=2))),
    (PearsonType.XI, _scipy_moments(stats.lomax(5))),
    (PearsonType.XII, _scipy_moments(stats.beta(2, 3, loc=-1, scale=2))),
]


@pytest.mark.parametrize(
    "ptype,params", GET_DIST_CASES, ids=lambda case: getattr(case, "name", str(case))
)
def test_get_dist_constructs_every_pearson_type(
    ptype: PearsonType, params: dict[str, float]
) -> None:
    dist = api.get_dist(ptype, **params)
    lower, upper = dist.support()
    x = dist.ppf(0.5)

    assert getattr(dist, "kind", None) == ptype
    assert np.isfinite(x)
    assert lower <= x <= upper
    assert np.isfinite(dist.pdf(x))
    assert dist.cdf(x) == pytest.approx(0.5, abs=1e-8)


@pytest.mark.parametrize("moments,expected", FROM_MOMENTS_CASES)
def test_from_moments_dispatches_representative_public_types(
    moments: tuple[float, float, float, float],
    expected: PearsonType,
) -> None:
    dist = api.from_moments(*moments)

    assert getattr(dist, "kind", None) == expected


@pytest.mark.parametrize("ptype,moments", RARE_DISPATCH_CASES)
def test_from_moments_dispatches_rare_type_branches(
    monkeypatch: pytest.MonkeyPatch,
    ptype: PearsonType,
    moments: tuple[float, float, float, float],
) -> None:
    monkeypatch.setattr(api, "classify_type", lambda *args, **kwargs: ptype)

    dist = api.from_moments(*moments)

    assert getattr(dist, "kind", None) == ptype


def test_fit_public_methods_and_errors() -> None:
    data = np.array([-1.0, -0.25, 0.0, 0.5, 1.25, 2.0, 2.5])

    mm = api.fit(data, method="MM")
    assert np.isfinite(mm.mean())
    with pytest.raises(UnsupportedTypeError, match="LMOM"):
        api.fit(data, method="LMOM")

    with pytest.raises(UnsupportedTypeError):
        api.fit(data, method="MLE")
    with pytest.raises(ValueError, match="Unknown fitting method"):
        api.fit(data, method="NOT_A_METHOD")


def test_vectorized_endpoint_behavior_matches_scalar_adapter_calls() -> None:
    dist = api.get_dist(PearsonType.IX, m=0.5, a=2.0, loc=0.25)
    lower, upper = dist.support()
    x = np.array([lower, np.nextafter(lower, upper), np.nextafter(upper, lower), upper])
    q = np.array([0.0, 0.25, 0.75, 1.0])

    assert np.allclose(dist.cdf(x), [dist.cdf(float(value)) for value in x])
    assert np.allclose(dist.ppf(q), [dist.ppf(float(value)) for value in q])


def test_loc_scale_parameter_mapping_preserves_support() -> None:
    normal = api.get_dist(PearsonType.NORMAL, loc=1.0, scale=2.0)
    beta = api.get_dist(PearsonType.I, a=2.0, b=3.0, loc=-2.0, scale=5.0)
    beta_logistic = api.get_dist(PearsonType.XII, m=2.0, n=3.0, lambda_=5.0, sigma=2.0)

    assert normal.stats(moments="mv") == pytest.approx((1.0, 4.0))
    assert beta.support() == pytest.approx((-2.0, 3.0))
    assert beta_logistic.support() == pytest.approx((3.0, 7.0))
