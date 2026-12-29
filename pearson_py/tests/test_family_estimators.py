"""Independent likelihood, L-moment, domain and sampling checks."""

from itertools import combinations

import numpy as np
import pytest
from scipy import integrate, optimize, stats

import pearson_py as pp
from pearson_py import PearsonType as P
from pearson_py.core import _estimators as estimators
from pearson_py.tests import estimator_validation as study

pytestmark = [pytest.mark.reference, pytest.mark.numerical]


def estimate(data, method, family, bounds=None):
    return pp.fit_with_diagnostics(data, method, family=family, bounds=bounds)


def reference(kind, params):
    p = params
    if kind == P.NORMAL:
        return stats.norm(p["loc"], p["scale"])
    if kind == P.I:
        return stats.beta(p["a"], p["b"], loc=p["loc"], scale=p["scale"])
    if kind in (P.II, P.VIII):
        a = p["m"] + int(kind == P.II)
        return stats.beta(a, a, loc=p["loc"] - p["a"], scale=2 * p["a"])
    if kind == P.III:
        return stats.gamma(p["k"], loc=p["loc"], scale=p["theta"])
    if kind == P.V:
        return stats.invgamma(p["m"], loc=p["loc"], scale=p["beta"])
    if kind == P.IX:
        return stats.beta(1, p["m"], loc=p["loc"] - p["a"], scale=p["a"])
    if kind == P.X:
        return stats.expon(loc=p["loc"], scale=p["theta"])
    if kind == P.XII:
        return stats.beta(p["m"], p["n"], loc=p["lambda_"] - p["sigma"], scale=2 * p["sigma"])
    raise AssertionError(kind)


@pytest.mark.parametrize("case", study.scenarios()[:10], ids=lambda c: c.label)
def test_mle_compared_with_independent_likelihood(case):
    x = case.reference.ppf((np.arange(64) + 0.5) / 64)
    law, d = estimate(x, "MLE", case.family, case.bounds)
    assert d.method == "MLE" and d.converged and d.n_outside == 0 and not d.matched_orders
    assert d.sample_l_moments is None and d.fitted_l_moments is None
    assert d.kind == case.family and d.n == len(x)
    if case.family == P.NORMAL:
        target = stats.norm.fit(x)
    elif case.family == P.X:
        target = stats.expon.fit(x) if case.bounds is None else stats.expon.fit(x, floc=-1)[1:]
    else:
        # Optimize the density directly, independently of the production scores.
        def nll(log_params):
            params = d.parameters
            params.update(zip(case.targets, np.exp(log_params), strict=True))
            return -reference(case.family, params).logpdf(x).sum()

        res = optimize.minimize(
            nll,
            np.log(list(case.targets.values())) + 0.1,
            method="Nelder-Mead",
            options=dict(xatol=1e-9, fatol=1e-10, maxiter=1000),
        )
        assert res.success
        target = np.exp(res.x)
        assert abs(res.fun + d.log_likelihood) < 1e-8
    np.testing.assert_allclose([d.parameters[k] for k in case.targets], target, rtol=2e-6)
    independent = reference(case.family, d.parameters)
    np.testing.assert_allclose(
        d.log_likelihood, independent.logpdf(x).sum(), atol=1e-10, rtol=1e-12
    )
    np.testing.assert_allclose(law.cdf(x), independent.cdf(x), atol=1e-12)


@pytest.mark.parametrize("case", study.scenarios()[:10], ids=lambda c: c.label)
def test_lmom_compared_with_pairwise_distances_and_integrated_cdf(case):
    x = case.reference.ppf((np.arange(64) + 0.5) / 64)
    _, d = estimate(x[::-1], "LMOM", case.family, case.bounds)
    assert d.method == "LMOM" and d.log_likelihood is None and d.converged
    pairwise = np.mean([abs(u - v) for u, v in combinations(x, 2)]) / 2
    np.testing.assert_allclose(d.sample_l_moments, [x.mean(), pairwise], rtol=1e-13, atol=1e-15)
    ref = reference(case.family, d.parameters)
    value, error = integrate.quad(
        lambda t: ref.cdf(t) * ref.sf(t), *ref.support(), epsabs=1e-11, epsrel=1e-11
    )
    assert error < 1e-9
    np.testing.assert_allclose(d.fitted_l_moments, [ref.mean(), value], rtol=1e-9, atol=2e-12)
    expected = (
        (2,)
        if case.family in (P.II, P.VIII)
        else (1,)
        if case.label in ("one_sided", "exponential_fixed")
        else (1, 2)
    )
    assert d.matched_orders == expected
    for order in expected:
        assert d.fitted_l_moments[order - 1] == pytest.approx(
            d.sample_l_moments[order - 1], rel=1e-10, abs=1e-12
        )


@pytest.mark.parametrize("method", ["MLE", "LMOM"])
def test_two_point_normal_does_not_use_ordinary_shape_classification(method):
    law, d = estimate([-1, 1], method, P.NORMAL)
    assert d.parameters["scale"] == pytest.approx(1 if method == "MLE" else np.sqrt(np.pi))
    assert d.parameters["loc"] == 0
    assert d.solver == "closed_form" and d.function_evaluations == 0
    assert d.equation_error is None
    params = d.parameters
    params["scale"] = 100
    assert d.parameters["scale"] != 100
    assert law.kind == P.NORMAL


@pytest.mark.parametrize("method", ["MLE", "LMOM"])
@pytest.mark.parametrize(
    "family,bounds,data",
    [
        (P.I, (0, 1), [0, 0.4, 0.8]),
        (P.XII, (0, 1), [0.2, 0.4, 1]),
        (P.III, (0, np.inf), [0, 1, 2]),
        (P.V, (0, np.inf), [-1, 1, 2]),
        (P.X, (0, np.inf), [-1, 0, 1]),
        (P.II, (0, 1), [0.01, 0.99]),
        (P.IX, (0, 1), [0.1, 0.2, 0.3]),
        (P.NORMAL, None, [1, 1]),
    ],
)
def test_inadmissible_fits_are_not_replaced(method, family, bounds, data):
    with pytest.raises(pp.MomentDomainError):
        estimate(data, method, family, bounds)


def test_included_uniform_boundary_and_infeasible_l_scale():
    _, d = estimate([0.4, 0.45, 0.6], "MLE", P.VIII, (0, 1))
    assert d.boundary and d.parameters["m"] == 1
    with pytest.raises(pp.MomentDomainError):
        estimate([0.4, 0.45, 0.6], "LMOM", P.VIII, (0, 1))
    with pytest.raises(pp.MomentDomainError):
        estimate([0.01, 0.99], "LMOM", P.I, (0, 1))


def test_exponential_location_and_support_are_estimator_specific():
    x = [0, 2, 2, 2, 2]
    _, d = estimate(x, "LMOM", P.X)
    assert d.parameters == pytest.approx({"theta": 0.8, "loc": 0.8})
    assert d.n_below == d.n_outside == 1
    _, d = estimate(x, "MLE", P.X)
    assert (
        d.boundary and d.n_outside == 0 and d.parameters == pytest.approx({"theta": 1.6, "loc": 0})
    )


@pytest.mark.parametrize("method", ["MLE", "LMOM"])
def test_extreme_scales_do_not_require_a_fourth_moment(method):
    for scale in [1e-100, 1e100]:
        law, d = estimate(np.array([1, 2, 3, 5, 7]) * scale, method, P.III, (0, np.inf))
        _, base = estimate([1, 2, 3, 5, 7], method, P.III, (0, np.inf))
        assert d.parameters["theta"] / scale == pytest.approx(base.parameters["theta"], rel=1e-11)
        assert np.isfinite(law.cdf(3 * scale))


@pytest.mark.parametrize(
    "solver,kind,bounds", [("brentq", P.III, (0, np.inf)), ("least_squares", P.I, (0, 1))]
)
def test_numerical_solver_failure_propagates(monkeypatch, solver, kind, bounds):
    def broken(*args, **kwargs):
        raise RuntimeError("forced failure")

    monkeypatch.setattr(estimators, solver, broken)
    with pytest.raises(pp.ConvergenceError):
        estimate([0.1, 0.2, 0.4, 0.7], "MLE", kind, bounds)


def test_sampling_records_are_paired_and_reproducible():
    report = study.run(seed=235, repeats=3, sizes=(32,))
    assert report == study.run(seed=235, repeats=3, sizes=(32,))
    assert len(report["records"]) == 12 * 3 * 2
    for a, b in zip(report["records"][::2], report["records"][1::2], strict=True):
        assert a["sample_sha256"] == b["sample_sha256"]
    for row in report["summary"]:
        assert row["attempted"] == row["successful"] + sum(row["failures"].values()) == 3
    assert any(r["status"] == "infeasible" for r in report["records"])


@pytest.mark.parametrize("method", ["MLE", "LMOM"])
@pytest.mark.parametrize("family", [P.IV, P.VI, P.VII, P.XI, None, "I"])
def test_unsupported_families_fail_before_sample_validation(method, family):
    for estimate_fn in (pp.fit, pp.fit_with_diagnostics):
        with pytest.raises(pp.UnsupportedTypeError, match=method):
            estimate_fn([np.nan], method, family=family)


@pytest.mark.parametrize(
    "family,bounds",
    [
        (P.NORMAL, (-np.inf, np.inf)),
        (P.I, None),
        (P.V, None),
        (P.VIII, (-np.inf, np.inf)),
        (P.X, (0, 1)),
        (P.III, (0, -np.inf)),
        (P.XII, (0, np.nan)),
        (P.I, "01"),
        (P.III, (-np.inf, 2)),
    ],
)
def test_estimator_requires_identifying_bounds(family, bounds):
    with pytest.raises(ValueError, match=r"bounds|origin"):
        pp.fit([0.2, 0.4, 0.6], "MLE", family=family, bounds=bounds)


def test_estimator_options_are_not_silently_reinterpreted():
    with pytest.raises(ValueError, match="family"):
        pp.fit([1, 2, 3], "MM", family=P.NORMAL)
    for keyword in [dict(convention="empirical"), dict(adopt_bounds=True)]:
        with pytest.raises(ValueError, match="MM"):
            pp.fit([1, 2, 3], "LMOM", family=P.NORMAL, **keyword)


@pytest.mark.parametrize(
    "data",
    [
        [],
        [0],
        [0, np.nan],
        [0, np.inf],
        np.ma.array([1.0, 2.0], mask=[False, True]),
        [1j, 2j],
        ["1", "2"],
        [[1, 2], [3, 4]],
        [2**56, 2**56 + 1],
    ],
)
def test_invalid_sample_is_never_filtered(data):
    with pytest.raises(ValueError):
        pp.fit(data, "MLE", family=P.NORMAL)


@pytest.mark.parametrize("method", ["MLE", "LMOM"])
def test_result_protocol_and_reconstruction(method):
    import pickle

    x = [0.15, 0.23, 0.25, 0.42, 0.67, 0.72]
    law = pp.fit(x, method, family=P.I, bounds=(0, 1))
    result = pp.fit_with_diagnostics(x, method, family=P.I, bounds=(0, 1))
    assert isinstance(result, pp.FitResult) and isinstance(
        result.diagnostics, pp.FamilyFitDiagnostics
    )
    replay, d = pickle.loads(pickle.dumps(result))
    assert d == result.diagnostics and d.n == len(x)
    assert d.bounds == d.support == (0, 1)
    assert d.function_evaluations > 0 and d.equation_error < 1e-9
    assert d.solver == ("least_squares" if method == "MLE" else "brentq")
    for model in [result.distribution, replay, pp.get_dist(d.kind, **d.parameters)]:
        np.testing.assert_allclose(model.cdf(x), law.cdf(x), rtol=1e-12)


def test_convergence_success_flag_alone_is_insufficient(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        estimators,
        "brentq",
        lambda *a, **k: (0.0, SimpleNamespace(converged=True, function_calls=1)),
    )
    with pytest.raises(pp.ConvergenceError, match="residual"):
        pp.fit([1, 2, 3], "MLE", family=P.III, bounds=(0, np.inf))
    monkeypatch.setattr(
        estimators,
        "least_squares",
        lambda *a, **k: SimpleNamespace(
            success=True, x=np.zeros(2), active_mask=np.zeros(2), nfev=1
        ),
    )
    with pytest.raises(pp.ConvergenceError, match="score"):
        pp.fit([0.2, 0.3, 0.4], "MLE", family=P.I, bounds=(0, 1))


def test_unresolved_shape_and_location_are_not_clipped():
    with pytest.raises(pp.PrecisionError):
        pp.fit([1, 1 + 1e-12], "MLE", family=P.III, bounds=(0, np.inf))
    with pytest.raises(pp.PrecisionError):
        pp.fit([1e15, 1e15 + 1, 1e15 + 3], "MLE", family=P.NORMAL)


def test_failed_simulations_are_retained_and_identified(monkeypatch):
    def fail(*a, **kw):
        raise pp.MomentDomainError("forced rejection")

    monkeypatch.setattr(study, "attempt", fail)
    report = study.run(repeats=1, sizes=(32,))
    assert len(report["records"]) == 24 and report["unexpected"] > 0
    assert all(
        r["status"] != "passed" and r["message"] == "forced rejection" for r in report["records"]
    )
    assert all(not s["conditional_errors"] for s in report["summary"])
