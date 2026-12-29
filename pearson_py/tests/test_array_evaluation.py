"""Check array dispatch and benchmark integrity without testing wall-clock speed."""

import argparse
import json
import warnings
from collections import Counter

import numpy as np
import pytest
from scipy import stats

import pearson_py as pp
from docs.examples import benchmark_runner as runner
from pearson_py.tests.test_scipy_protocol import DIST_PARAMS

pytestmark = [pytest.mark.core, pytest.mark.protocol]


@pytest.mark.parametrize("generator,params,name", DIST_PARAMS)
def test_strided_batches_keep_shape_and_match_scalar_values(generator, params, name):
    law = generator(**params)
    grid = np.linspace(0.05, 0.95, 24).reshape(3, 8)[:, ::-2]
    for method in runner.OPERATIONS:
        f = getattr(law, method)
        values = grid if method in ("ppf", "isf") else law.ppf(grid)
        actual = f(values)
        expected = np.array([[f(float(v)) for v in row] for row in values])
        np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)
        assert np.shape(f(np.empty((2, 0)))) == (2, 0)


@pytest.mark.parametrize("method", runner.OPERATIONS)
def test_mixed_shapes_after_scipy_masking(method):
    # The reduced array can contain equal values even if the original shapes
    # differ. Each row must still use its own shape wherever it is valid.
    q = np.array([[0.01, 0.4, 0.7, 0.99]])
    a = np.array([[1.0], [2.0], [3.0]])
    z = q if method in ("ppf", "isf") else np.array([[-3.0, -1.0, 0.0, 2.0]])
    actual = getattr(pp.TypeVI, method)(z, a, 6.0, loc=-1.0, scale=1.5)
    expected = np.vstack(
        [getattr(pp.TypeVI, method)(z[0], float(v), 6.0, loc=-1.0, scale=1.5) for v in a[:, 0]]
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("route", ["get_dist", "from_moments", "reflected"])
def test_one_scipy_call_per_log_tail_batch(monkeypatch, route):
    laws = {
        "get_dist": pp.get_dist(pp.PearsonType.III, k=4, scale=0.5),
        "from_moments": pp.from_moments(2, 1, 1, 4.5),
        "reflected": pp.from_moments(-2, 1, -1, 4.5),
    }
    x = np.linspace(0.1, 10, 128)
    expected = stats.gamma.logsf(x, 4, scale=0.5)
    original = stats.gamma.logsf
    sizes = []

    def count(values, *args, **kwargs):
        sizes.append(np.size(values))
        return original(values, *args, **kwargs)

    monkeypatch.setattr(stats.gamma, "logsf", count)
    actual = laws[route].logcdf(-x) if route == "reflected" else laws[route].logsf(x)
    np.testing.assert_allclose(actual, expected, rtol=1e-13)
    assert sizes == [x.size]


@pytest.mark.parametrize("method", ["cdf", "sf", "logcdf", "logsf"])
def test_beta_special_tails_and_invalid_entries_keep_scalar_semantics(method):
    a = np.array([0.1, 0.5, 3.0, 100.0, 1.0, 2.0])[:, None]
    b = np.array([0.7, 2.0, 12.0, 1.0, 100.0, 3.0])[:, None]
    tiny = np.nextafter(0.0, 1.0)
    x = np.array([-np.inf, 0.0, tiny, 1e-12, 0.01, 2.0, 5.0, 9.99999, 10.0, np.inf, np.nan])
    evaluate = getattr(pp.TypeI, method)
    actual = evaluate(x, a, b, scale=10)
    expected = np.array(
        [
            [evaluate(v, alpha, beta, scale=10) for v in x]
            for alpha, beta in zip(a[:, 0], b[:, 0], strict=True)
        ]
    )
    np.testing.assert_allclose(actual, expected, rtol=5e-14, atol=0, equal_nan=True)
    invalid = evaluate([0, 0.5, 1], [-1, 1, np.inf], 2)
    assert np.isnan(invalid[[0, 2]]).all() and np.isfinite(invalid[1])


@pytest.mark.parametrize("method", ["ppf", "isf"])
def test_batch_inverse_retains_quantile_warnings_and_order(method):
    evaluate = getattr(pp.TypeI, method)
    q = np.array([np.nan, -0.1, 0.0, 1e-12, 1e-5, 0.4, 0.7, 1 - 1e-6, 1.0, 2.0])
    alpha = np.array([[0.1], [4.0], [2.0]])
    beta = np.array([[1.0], [0.1], [5.0]])
    with warnings.catch_warnings(record=True) as batch:
        warnings.simplefilter("always")
        actual = evaluate(q, alpha, beta, loc=1.0, scale=3.0)
    with warnings.catch_warnings(record=True) as scalar:
        warnings.simplefilter("always")
        expected = np.array(
            [
                [evaluate(v, a, b, loc=1.0, scale=3.0) for v in q]
                for a, b in zip(alpha[:, 0], beta[:, 0], strict=True)
            ]
        )
    np.testing.assert_array_equal(actual, expected)
    assert scalar and all(w.category is pp.BetaQuantilePrecisionWarning for w in scalar)
    assert [str(w.message) for w in batch] == [str(w.message) for w in scalar]


def test_regular_beta_batches_do_not_call_the_scalar_probability(monkeypatch):
    from pearson_py.types import _beta_numerics as beta

    def unexpected(*args, **kw):
        pytest.fail("ordinary interior value sent to scalar fallback")

    monkeypatch.setattr(beta, "physical_beta_probability", unexpected)
    q = np.linspace(0.01, 0.99, 64)
    law = pp.TypeI(2.5, 3.5)
    np.testing.assert_allclose(law.cdf(law.ppf(q)), q, atol=2e-14, rtol=0)
    np.testing.assert_allclose(law.logsf(law.isf(q)), np.log(q), atol=2e-14, rtol=0)


def test_type_xi_pdf_preserves_near_endpoint_decay_and_representable_far_tail():
    # At x = c / m the density divided by m tends to exp(-c).
    c = np.array([1.0, 2.0])
    m = 1e18
    np.testing.assert_allclose(pp.TypeXI.pdf(c / m, m) / m, np.exp(-c), rtol=1e-14)
    # With m=2 the denominator overflows but the density is still positive.
    np.testing.assert_allclose(pp.TypeXI.pdf(c * 1e103, 2), 2e-309 / c**3, rtol=2e-13, atol=0)
    # Different shapes in a single call use the scalar fallback.
    mixed = pp.TypeXI.pdf([1 / m, 1e103], [m, 2])
    np.testing.assert_allclose(mixed, [m / np.e, 2e-309], rtol=2e-13, atol=0)


def test_benchmark_covers_the_declared_grid_and_finite_outputs():
    result = runner.run(argparse.Namespace(size=4, iv_size=3, repeats=1, scalar_loops=1, case=None))
    json.dumps(result, allow_nan=False)
    rows = result["results"]
    assert result["failures"] == 0
    assert len(rows) == 51 * (1 + 2 * len(runner.OPERATIONS))
    assert len({(r["case"], r["constructor"], r["operation"], r["mode"]) for r in rows}) == len(
        rows
    )
    assert Counter(r["constructor"] for r in rows if r["mode"] == "construction") == {
        "generator": 13,
        "get_dist": 13,
        "from_moments": 11,
        "fit": 7,
        "fit_with_diagnostics": 7,
    }
    assert {r["case"] for r in rows} == {k.name for k in pp.PearsonType} | {"III_reflected"}
    for case in runner.cases():
        subset = [r for r in rows if r["case"] == case.name]
        assert len({r["grid_sha256"] for r in subset}) == 1
        assert all(len(r["ns_per_call"]) == 1 and np.isfinite(r["max_abs_error"]) for r in subset)


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1e5])
def test_benchmark_retains_failed_measurements_and_continues(monkeypatch, bad):
    monkeypatch.setattr(
        pp.Normal.__class__, "cdf", lambda self, x, *args, **kwargs: np.full_like(x, bad)
    )
    result = runner.run(
        argparse.Namespace(size=3, iv_size=3, repeats=1, scalar_loops=1, case=["NORMAL", "III"])
    )
    rows = result["results"]
    assert result["failures"] == 10
    failed = [row for row in rows if row["status"] == "failed"]
    assert all(r["case"] == "NORMAL" and r["operation"] == "cdf" and "error" in r for r in failed)
    assert rows[-1]["case"] == "III" and rows[-1]["status"] == "passed"
