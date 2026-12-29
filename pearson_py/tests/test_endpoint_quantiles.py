"""Independent checks of endpoint-relative coordinates and their float projections."""

import math
import pickle
import warnings
from dataclasses import replace

import numpy as np
import pytest

import pearson_py as pp
from pearson_py import PearsonType as P

pytestmark = [pytest.mark.numerical, pytest.mark.protocol]


@pytest.mark.parametrize(
    "kind,params",
    [
        (P.I, dict(a=0.05, b=1, loc=4, scale=4)),
        (P.II, dict(m=1, a=2, loc=6)),
        (P.VIII, dict(m=0.5, a=2, loc=6)),
        (P.IX, dict(m=0.05, a=4, loc=8)),
        (P.XII, dict(m=1, n=0.05, lambda_=6, sigma=2)),
    ],
)
@pytest.mark.parametrize("survival", [False, True])
def test_extended_both_tails_and_analytic_coordinates(kind, params, survival):
    law = pp.get_dist(kind, **params)
    assert isinstance(law, pp.BoundedPearson)
    assert law.support() == (4, 8)
    q = np.array([[1e-20, 1e-9, 0.25], [0.5, 0.75, 1 - 1e-10]])[:, ::-1]
    inv = law.isf_extended if survival else law.ppf_extended
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = inv(q)
        actual = law.sf_extended(x) if survival else law.cdf_extended(x)
    assert isinstance(x, pp.EndpointQuantile)
    np.testing.assert_allclose(actual, q, rtol=5e-13, atol=0)
    np.testing.assert_allclose(law.cdf_extended(x) + law.sf_extended(x), 1, atol=3e-15, rtol=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pp.BetaQuantilePrecisionWarning)
        proj = law.isf(q) if survival else law.ppf(q)
    np.testing.assert_array_equal(x.value, proj)
    assert np.all((0 <= x.distance) & (x.distance <= 2 + 1e-14))
    for ix in np.ndindex(q.shape):
        point = inv(q[ix])
        assert point.endpoint == (8 if point.side == "upper" else 4)
        for name in ("distance", "side", "endpoint", "value", "log_distance"):
            assert getattr(point, name) == getattr(x, name)[ix]
        # Exact physical CDFs of the chosen families, no inverse-beta calls.
        prob = q[ix] if survival == (point.side == "upper") else 1 - q[ix]
        t = point.distance / 4
        if kind == P.II:
            assert t * t * (3 - 2 * t) == pytest.approx(prob, rel=2e-13, abs=0)
        elif kind == P.VIII:
            assert t == pytest.approx(math.sin(math.pi * prob / 2) ** 2, rel=2e-13, abs=0)
        elif (kind == P.I) == (point.side == "lower"):
            assert point.log_distance == pytest.approx(
                math.log(4) + 20 * math.log(prob), abs=2e-12, rel=0
            )
        else:
            assert t == pytest.approx(-math.expm1(20 * math.log1p(-prob)), rel=2e-13, abs=0)


def test_shifted_quartile_retains_resolution_from_moment_fit():
    law = pp.from_moments(0, 1, math.sqrt(3.4), 4.5)
    assert isinstance(law, pp.BoundedPearson)
    with pytest.warns(pp.BetaQuantilePrecisionWarning):
        rounded = law.ppf(0.25)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for d in [law, pickle.loads(pickle.dumps(law))]:
            for x in [d.ppf_extended(0.25), d.isf_extended(0.75)]:
                assert x.value == rounded == x.endpoint == d.support()[0]
                assert x.side == "lower"
                assert x.distance == pytest.approx(1.5679708786645e-39, rel=2e-11, abs=0)
                assert 0 < x.distance < math.ulp(x.endpoint)
                assert d.cdf(x.value) == 0
                assert d.cdf_extended(x) == pytest.approx(0.25, abs=2e-15, rel=0)
                assert d.sf_extended(x) == pytest.approx(0.75, abs=2e-15, rel=0)


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("width", [1.0, 1e300])
def test_underflow_recovers_log_distance_even_before_rescaling(upper, width):
    law = pp.TypeI(1, 0.001, loc=-width, scale=width) if upper else pp.TypeI(0.001, 1, scale=width)
    inv = law.isf_extended if upper else law.ppf_extended
    tail = law.sf_extended if upper else law.cdf_extended
    # The unit distance 0.4**1000 rounds to zero before rescaling.
    q = 0.4
    x = inv(q)
    assert x.side == ("upper" if upper else "lower")
    assert x.log_distance == pytest.approx(math.log(width) + 1000 * math.log(q), rel=2e-15)
    assert (x.distance == 0) == (width == 1)
    assert tail(x) == pytest.approx(q, rel=2e-13)
    assert inv(0).log_distance == -math.inf
    assert tail(inv(0)) == 0


def test_extreme_upper_probability_does_not_round_through_one_minus_q():
    law = pp.TypeIX(0.5, loc=5, scale=2)
    x = law.isf_extended(1e-100)
    assert x.endpoint == x.value == 5
    assert x.distance == pytest.approx(2e-200, rel=1e-13, abs=0)
    assert law.sf_extended(x) == pytest.approx(1e-100, rel=1e-13, abs=0)
    assert law.cdf_extended(x) == 1


def test_forward_evaluation_uses_distance_and_receiving_law():
    law = pp.TypeI(1, 1, loc=2, scale=2)
    other = pp.TypeI(2, 1, loc=2, scale=2)
    x = law.ppf_extended(0.25)
    # A CDF evaluated under another shape has to use the physical coordinate.
    assert other.cdf_extended(x) == pytest.approx(0.0625)
    assert other.sf_extended(x) == pytest.approx(0.9375)
    assert law.cdf_extended(replace(x, value=math.nan)) == pytest.approx(0.25)
    with pytest.raises(ValueError, match="support"):
        pp.TypeI(1, 1, loc=5).cdf_extended(x)
    with pytest.raises(ValueError, match="distance"):
        law.cdf_extended(replace(x, distance=-1))
    with pytest.raises(TypeError, match="EndpointQuantile"):
        law.sf_extended(x.value)
    assert not isinstance(pp.from_moments(0, 1, 0, 3), pp.BoundedPearson)


def test_parameter_broadcast_endpoints_invalid_inputs_and_empty_arrays():
    law = pp.TypeI([[0.1], [1]], [[1], [0.2]], loc=[[4], [6]], scale=2)
    q = np.array([-1, 0, 0.02, 0.5, 0.95, 1, 2, np.nan])
    for inverse, forward in [
        (law.ppf_extended, law.cdf_extended),
        (law.isf_extended, law.sf_extended),
    ]:
        x = inverse(q)
        actual = forward(x)
        assert actual.shape == (2, 8)
        np.testing.assert_allclose(actual[:, 1:6], np.tile(q[1:6], (2, 1)), rtol=2e-13, atol=0)
        assert np.all(x.side[:, [0, 6, 7]] == "invalid")
        assert np.isnan(actual[:, [0, 6, 7]]).all()
        assert np.isneginf(x.log_distance[:, [1, 5]]).all()
        assert not x.value.flags.writeable
        assert forward(inverse(np.empty((1, 0)))).shape == (2, 0)


def test_inaccurate_extended_inverse_fails_explicitly(monkeypatch):
    from pearson_py.types import _beta_numerics as beta

    law = pp.TypeI(1, 1)
    monkeypatch.setattr(beta, "betaincinv", lambda *args: 0.375)
    with pytest.raises(pp.PrecisionError, match="probability check"):
        law.ppf_extended(0.25)
