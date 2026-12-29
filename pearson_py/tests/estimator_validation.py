"""Seeded matched sampling experiments for fixed-family estimation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

import pearson_py as pp
from pearson_py import PearsonType as P


@dataclass(frozen=True)
class Scenario:
    label: str
    family: P
    reference: object
    bounds: tuple[float, float] | None
    targets: dict[str, float]


def scenarios():
    """Set targets in public parameter names independently of the constructors."""
    unit = (0.0, 1.0)
    right = (-1.0, math.inf)
    return [
        Scenario("normal", P.NORMAL, stats.norm(3, 2), None, dict(loc=3.0, scale=2.0)),
        Scenario("beta", P.I, stats.beta(2, 5), unit, dict(a=2.0, b=5.0)),
        Scenario("symmetric", P.II, stats.beta(3, 3), unit, dict(m=2.0)),
        Scenario("gamma", P.III, stats.gamma(3, loc=-1, scale=2), right, dict(k=3.0, theta=2.0)),
        Scenario(
            "inverse_gamma", P.V, stats.invgamma(4, loc=-1, scale=3), right, dict(m=4.0, beta=3.0)
        ),
        Scenario("u_shaped", P.VIII, stats.beta(0.5, 0.5), unit, dict(m=0.5)),
        Scenario("one_sided", P.IX, stats.beta(1, 0.5), unit, dict(m=0.5)),
        Scenario("exponential_fixed", P.X, stats.expon(loc=-1, scale=2), right, dict(theta=2.0)),
        Scenario(
            "exponential_free", P.X, stats.expon(loc=-1, scale=2), None, dict(loc=-1.0, theta=2.0)
        ),
        Scenario(
            "bounded", P.XII, stats.beta(3, 2, loc=-2, scale=4), (-2.0, 2.0), dict(m=3.0, n=2.0)
        ),
        Scenario("near_uniform_II", P.II, stats.beta(1.05, 1.05), unit, dict(m=0.05)),
        Scenario("near_uniform_VIII", P.VIII, stats.beta(0.95, 0.95), unit, dict(m=0.95)),
    ]


def infeasible(case, method, data):
    """Check admissibility separately using rank weights and the uniform score."""
    if case.family not in (P.I, P.II, P.VIII, P.IX, P.XII):
        return False
    lo, hi = case.bounds
    y = (data - lo) / (hi - lo)
    if method == "MLE":
        if case.family == P.II:
            return bool(np.mean(np.log(y * (1 - y))) <= -2)
        if case.family == P.IX:
            return bool(np.mean(np.log1p(-y)) >= -1)
        return False
    n = len(y)
    scale = np.dot(2 * np.arange(n) + 1 - n, np.sort(y)) / (n * (n - 1))
    if case.family == P.II:
        return bool(scale >= 1 / 6)
    if case.family == P.VIII:
        return bool(scale < 1 / 6 or scale >= 0.25)
    if case.family == P.IX:
        return bool(y.mean() <= 0.5)
    return bool(scale >= y.mean() * (1 - y.mean()))


def attempt(case, method, data):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        law, fit = pp.fit_with_diagnostics(data, method, family=case.family, bounds=case.bounds)
        if fit.kind != case.family or fit.method != method or not fit.converged:
            raise AssertionError("Incorrect estimator dispatch")
        if case.bounds is not None and fit.support != case.bounds:
            raise AssertionError("Fixed endpoints moved")
        lo, hi = law.support()
        if fit.n_outside != np.count_nonzero((data < lo) | (data > hi)):
            raise AssertionError("Incorrect support count")
        if method == "MLE" and (fit.n_outside or not math.isfinite(fit.log_likelihood)):
            raise AssertionError("Invalid fitted likelihood")
        values = {name: fit.parameters[name] for name in case.targets}
        if not all(map(math.isfinite, values.values())):
            raise AssertionError("Nonfinite estimate")
        return dict(
            status="passed",
            parameters=values,
            n_outside=fit.n_outside,
            boundary=fit.boundary,
            solver=fit.solver,
            function_evaluations=fit.function_evaluations,
            equation_error=fit.equation_error,
        )


def summarize(case, method, size, records):
    successful = [r for r in records if r["status"] == "passed"]
    errors = {}
    if successful:
        for name, target in case.targets.items():
            differences = np.array([r["parameters"][name] - target for r in successful])
            errors[name] = dict(
                target=target,
                bias=float(differences.mean()),
                rmse=float(np.sqrt(np.mean(differences**2))),
                bias_mcse=float(differences.std(ddof=1) / math.sqrt(len(successful)))
                if len(successful) > 1
                else None,
            )
    return dict(
        scenario=case.label,
        family=case.family.name,
        method=method,
        n=size,
        attempted=len(records),
        successful=len(successful),
        failures=dict(Counter(r["exception"] for r in records if r["status"] != "passed")),
        boundary_fits=sum(r["boundary"] for r in successful),
        fits_excluding_data=sum(r["n_outside"] > 0 for r in successful),
        conditional_errors=errors,
    )


def run(seed=235, repeats=100, sizes=(32, 256)):
    """Share each draw across methods and retain every failed replicate."""
    if repeats < 1 or not sizes or min(sizes) < 2 or len(set(sizes)) != len(sizes):
        raise ValueError("Use positive repeats and distinct sample sizes of at least two")
    summary = []
    records = []
    unexpected = 0
    for index, case in enumerate(scenarios()):
        for n in sizes:
            batches = {"MLE": [], "LMOM": []}
            for i in range(repeats):
                rng = np.random.default_rng([seed, index, n, i])
                x = case.reference.rvs(size=n, random_state=rng)
                signature = hashlib.sha256(np.asarray(x, dtype="<f8").tobytes()).hexdigest()
                for method, rows in batches.items():
                    excluded = infeasible(case, method, x)
                    try:
                        result = attempt(case, method, x)
                        if excluded:
                            raise AssertionError("Accepted a fit outside the estimator domain")
                    except Exception as exc:
                        expected = excluded and isinstance(exc, pp.MomentDomainError)
                        unexpected += int(not expected)
                        result = dict(
                            status="infeasible" if expected else "error",
                            exception=type(exc).__name__,
                            message=str(exc),
                        )
                    row = dict(
                        scenario=case.label,
                        n=n,
                        replicate=i,
                        method=method,
                        sample_sha256=signature,
                        **result,
                    )
                    records.append(row)
                    rows.append(row)
            for method, rows in batches.items():
                summary.append(summarize(case, method, n, rows))
                if not summary[-1]["successful"]:
                    unexpected += 1
    root = Path(pp.__file__).resolve().parent
    files = [p for base in (root, root / "core", root / "types") for p in base.glob("*.py")]
    return dict(
        schema_version=1,
        seed=seed,
        repeats=repeats,
        sizes=list(sizes),
        unexpected=unexpected,
        environment=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            pearson_py=pp.__version__,
            platform=platform.platform(),
        ),
        source_sha256={
            **{
                p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in files
            },
            "tests/estimator_validation.py": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
        },
        summary=summary,
        records=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=235)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 256])
    args = parser.parse_args()
    result = run(args.seed, args.repeats, args.sizes)
    print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2))
    return int(bool(result["unexpected"]))


if __name__ == "__main__":
    raise SystemExit(main())
