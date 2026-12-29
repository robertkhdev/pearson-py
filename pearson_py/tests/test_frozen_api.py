"""Cross-constructor contracts for the public distribution interface."""

import copy
import math
import pickle
from typing import get_type_hints

import numpy as np
import pytest

import pearson_py as pp
from pearson_py import PearsonType as P
from pearson_py.tests.test_scipy_protocol import DIST_PARAMS

pytestmark = [pytest.mark.core, pytest.mark.protocol]


@pytest.mark.parametrize("tol", [0, -1e-9, np.inf, -np.inf, np.nan, True, None, "1e-6", [1e-8], 1j])
def test_invalid_classification_tolerance(tol):
    with pytest.raises(ValueError, match="tol"):
        pp.classify_type(0, 1, 0, 3, tol=tol)


def test_boundary_tolerance_matches_uniform_recovery():
    assert pp.classify_type(0, 1, 0, 3, tol=np.float64(1e-12)) == P.NORMAL
    for offset in (-5e-7, -2e-8, 2e-8, 5e-7):
        law = pp.from_moments(0, 1, 0, 1.8 + offset)
        assert law.kind == (P.VIII if offset < 0 else P.II)
        assert law.stats(moments="k") + 3 == pytest.approx(1.8 + offset, abs=2e-14, rel=0)
    for offset in (-5e-9, 0, 5e-9):
        law = pp.from_moments(0, 1, 0, 1.8 + offset)
        assert law.kind == P.VIII
        assert law.stats(moments="k") + 3 == pytest.approx(1.8, abs=1e-14, rel=0)


ALIASES = [
    (P.II, "a", "scale"),
    (P.III, "theta", "scale"),
    (P.V, "beta", "scale"),
    (P.VI, "theta", "scale"),
    (P.VIII, "a", "scale"),
    (P.IX, "a", "scale"),
    (P.X, "theta", "scale"),
    (P.XI, "b", "scale"),
    (P.XII, "sigma", "scale"),
    (P.XII, "lambda_", "loc"),
]


@pytest.mark.parametrize("kind,family,generic", ALIASES)
def test_named_and_generic_parameters_are_exclusive_aliases(kind, family, generic):
    values = np.array([1.5, 3.0])
    expected = pp.get_dist(kind, **{family: values})
    actual = pp.get_dist(kind, **{generic: values})
    for name in ("support", "median", "entropy"):
        np.testing.assert_allclose(getattr(actual, name)(), getattr(expected, name)())
    np.testing.assert_allclose(actual.moment(1), expected.moment(1))
    for other in (values, 2.0):
        with pytest.raises(ValueError, match="both") as issue:
            pp.get_dist(kind, **{family: values, generic: other})
        assert repr(family) in str(issue.value) and repr(generic) in str(issue.value)


def test_type_iv_direct_legacy_names_remain_exclusive():
    from pearson_py.types.type4_general import Type4Spec

    assert Type4Spec(alpha=2, lambda_=3).pdf(1) == Type4Spec(scale=2, loc=3).pdf(1)
    for pair in (dict(alpha=4, scale=1), dict(lambda_=3, loc=0)):
        with pytest.raises(ValueError, match="both"):
            Type4Spec(**pair)


def test_generic_scale_does_not_replace_beta_shapes():
    from scipy.stats import beta

    d = pp.get_dist(P.I, a=2, b=3, scale=4, loc=1)
    assert d.mean() == pytest.approx(beta.mean(2, 3, loc=1, scale=4))
    # The SciPy generators retain a distinct outer affine transform.
    assert pp.TypeII(1, 2, scale=3).support() == (-6, 6)
    assert pp.TypeX(2, scale=3).mean() == pytest.approx(6)


@pytest.mark.parametrize("fun", [pp.get_dist, pp.from_moments, pp.fit])
def test_public_frozen_return_annotation(fun):
    assert get_type_hints(fun)["return"] is pp.FrozenPearson


@pytest.mark.parametrize("generator,params,name", DIST_PARAMS)
def test_generated_frozen_serialized_protocols(generator, params, name):
    law = generator(**params)
    assert isinstance(law, pp.FrozenPearson)
    assert law.kind is (P.NORMAL if name == "Normal" else P[name[4:]])
    q = np.array([0.1, 0.5, 0.9])
    x = generator.ppf(q, **params)
    for clone in (law, copy.copy(law), copy.deepcopy(law), pickle.loads(pickle.dumps(law))):
        assert clone.kind is law.kind
        assert isinstance(clone, pp.FrozenPearson)
        for method in ("pdf", "logpdf", "cdf", "logcdf", "sf", "logsf", "ppf", "isf"):
            arg = q if method in ("ppf", "isf") else x
            np.testing.assert_allclose(
                getattr(clone, method)(arg),
                getattr(generator, method)(arg, **params),
                atol=1e-11,
                rtol=1e-11,
            )
        np.testing.assert_allclose(clone.moment(2), generator.moment(2, **params))
        limit = clone.moment_existence_limit(strict=True)
        if law.kind not in {P.IV, P.V, P.VI, P.VII, P.XI}:
            assert limit == math.inf
        for order in range(8):
            assert clone.moment_exists(order, strict=True) == (order < limit)
            assert math.isfinite(clone.moment(order)) == (order < limit)
        np.testing.assert_allclose(
            clone.stats("mvsk"), generator.stats(moments="mvsk", **params), equal_nan=True
        )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: pp.get_dist(P.I, a=1, b=0.5, loc=-1),
        lambda: pp.from_moments(3, 2, 1, 4.5),
        lambda: pp.from_moments(3, 2, -1, 4.5),
        lambda: pp.from_moments(3, 2, 0.5, 4),
        lambda: pp.fit([1, 2, 4, 6, 9]),
    ],
)
@pytest.mark.parametrize("rng", [lambda: 42, lambda: np.random.default_rng(42)])
def test_assigned_random_stream_continues_after_serialization(factory, rng):
    law, control = factory(), factory()
    law.random_state = rng()
    control.random_state = rng()
    np.testing.assert_array_equal(law.rvs(3), control.rvs(3))
    # A one-call seed must leave the assigned stream untouched.
    law.rvs(3, random_state=42)
    restored = pickle.loads(pickle.dumps(law))
    assert isinstance(restored, pp.FrozenPearson)
    next_sample = control.rvs(4)
    np.testing.assert_array_equal(law.rvs(4), next_sample)
    np.testing.assert_array_equal(restored.rvs(4), next_sample)


def test_unfrozen_generator_serializes_rng_and_bounds_shape_cache():
    generator = pickle.loads(pickle.dumps(pp.TypeIII))
    generator.random_state = 57
    generator.rvs(2, size=2)
    clone = pickle.loads(pickle.dumps(generator))
    np.testing.assert_array_equal(generator.rvs(2, size=5), clone.rvs(2, size=5))
    initial = generator._spec_cache_info()
    assert initial.maxsize == 128
    generator.cdf(1, np.arange(1, 301))
    after = generator._spec_cache_info()
    assert after.currsize == after.maxsize
    generator.cdf(1, 300)
    assert generator._spec_cache_info().hits > after.hits


@pytest.mark.parametrize(
    "make",
    [
        lambda: pp.TypeIII(3, scale=0),
        lambda: pp.TypeIV(1 + 1j, 0),
        lambda: pp.get_dist(P.III, k=None),
        lambda: pp.get_dist(P.NORMAL, loc=2j),
        lambda: pp.TypeI(1, 1, loc=math.nan),
        lambda: pp.TypeVIII([0.5, 1.0000000000001]),
        lambda: pp.TypeIX([0.5, 1]),
        lambda: pp.TypeVI([2, 3], [5, 6, 7]),
        lambda: pp.get_dist(P.III, k=[1, 2], theta=[1, 2, 3]),
    ],
)
def test_invalid_frozen_parameters_rejected_before_evaluation(make):
    with pytest.raises(ValueError):
        make()


def test_public_precision_and_domain_diagnostics():
    from pearson_py.types._beta_numerics import BetaQuantilePrecisionWarning

    assert pp.BetaQuantilePrecisionWarning is BetaQuantilePrecisionWarning
    with pytest.warns(pp.PearsonPrecisionWarning, match="probability_bracket"):
        pp.get_dist(P.I, a=0.1, b=1, loc=1).ppf(1e-4)
    with pytest.raises(pp.PrecisionError, match="float64"):
        pp.get_dist(P.IV, m=1e308)
    with pytest.raises(pp.PrecisionError, match="support"):
        pp.get_dist(P.I, loc=1e20, scale=1)
    with pytest.raises(pp.PrecisionError, match="support"):
        pp.from_moments(1e20, 1, 0, 2.4)
    with pytest.raises(pp.MomentDomainError):
        pp.from_moments(1, -1, 0, 3)
    assert issubclass(pp.PrecisionError, ValueError)
    assert issubclass(pp.ConvergenceError, RuntimeError)


def test_unreliable_quadrature_surfaces_convergence_errors(monkeypatch):
    from pearson_py.types import _beta_numerics as beta
    from pearson_py.types import type4_general as iv

    for module in (beta, iv):
        monkeypatch.setattr(module, "quad", lambda *args, **kwargs: (0.5, 0.2, {}, "failed"))
    with pytest.raises(pp.ConvergenceError, match="quadrature"):
        pp.get_dist(P.IV, m=4.111, nu=1.037)
    with pytest.raises(pp.ConvergenceError, match="quadrature"):
        pp.get_dist(P.I, a=500, b=2).logcdf(1e-8)


def test_root_solver_failure_preserves_cause(monkeypatch):
    from pearson_py.types import type4_general as iv

    def failed(*args, **kwargs):
        raise RuntimeError("iteration limit")

    monkeypatch.setattr(iv, "brentq", failed)
    with pytest.raises(pp.ConvergenceError, match="quantile") as issue:
        pp.get_dist(P.IV, m=4, nu=1).ppf(1e-14)
    assert isinstance(issue.value.__cause__, RuntimeError)


@pytest.mark.parametrize(
    "generator,params",
    [
        (pp.TypeII, ([1, -0.5], 1)),
        (pp.TypeVIII, ([1, 2],)),
        (pp.TypeIX, ([0.5, 5],)),
        (pp.TypeI, ([1, np.inf], 1)),
        (pp.TypeXII, ([1, 0], 1)),
    ],
)
def test_generator_masks_only_invalid_bounded_shapes(generator, params):
    for method in ("pdf", "logpdf", "cdf", "sf", "logcdf", "logsf", "ppf", "isf"):
        evaluate = getattr(generator, method)
        x = np.array([[0.25], [0.75]])
        if method not in ("ppf", "isf") and generator is pp.TypeIX:
            x = -x
        actual = evaluate(x, *params)
        np.testing.assert_allclose(actual[:, 0], evaluate(x[:, 0], params[0][0], *params[1:]))
        assert np.isnan(actual[:, 1]).all()
    with pytest.raises(ValueError):
        generator(*params)
    with pytest.raises(ValueError):
        generator.rvs(*params, random_state=0)


def test_collapsed_support_rejected_before_draw():
    with pytest.raises(pp.PrecisionError):
        pp.TypeII.rvs(1, 1, loc=1e20, random_state=42)
    with pytest.raises(pp.PrecisionError):
        pp.TypeII(1, 1e-200, scale=1e-200)


@pytest.mark.parametrize(
    "result", [(0.5, 0.2, {}), (0.5, math.nan, {}), (math.inf, 0, {}), (0.5, 0, {}, "failed")]
)
def test_unreliable_error_estimate_is_never_published(monkeypatch, result):
    from pearson_py.types import _beta_numerics as beta

    monkeypatch.setattr(beta, "quad", lambda *args, **kwargs: result)
    with pytest.raises(pp.ConvergenceError, match="quadrature"):
        pp.TypeI.logcdf(1e-8, 500, 2)


def test_shape_cache_reuse_keeps_generators_independent():
    left = pp.get_dist(P.III, k=3)
    right = pp.get_dist(P.III, k=3)
    assert type(left.dist) is type(right.dist)
    assert left.dist is not right.dist
    left.random_state = 10
    right.random_state = 10
    np.testing.assert_array_equal(left.rvs(3), right.rvs(3))


def test_classification_at_exact_tolerance_edge():
    # A power of two makes these boundaries exactly representable.
    eps = 2**-20
    assert pp.classify_type(0, 1, 0, 3 - eps, tol=eps) == P.II
    assert pp.classify_type(0, 1, 0, 3 + eps, tol=eps) == P.VII
    assert pp.classify_type(0, 1, 0, 3 - eps / 2, tol=eps) == P.NORMAL


def test_type_iv_quantile_recovers_when_optional_initializer_fails(monkeypatch):
    from pearson_py.types import type4_general as iv

    def failed(*args, **kwargs):
        raise RuntimeError("dense initializer failed")

    monkeypatch.setattr(iv, "solve_ivp", failed)
    law = pp.get_dist(P.IV, m=3.456, nu=1.357)
    np.testing.assert_allclose(law.cdf(law.ppf([0.3, 0.8])), [0.3, 0.8], rtol=0, atol=2e-12)
