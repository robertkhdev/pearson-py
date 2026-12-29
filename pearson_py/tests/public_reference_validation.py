"""Run self-contained public validation against Python-generated references.

Usage: python -m pearson_py.tests.public_reference_validation --check

This does not load a stored numerical baseline. Every expected distribution,
PDF, CDF and moment is recomputed from the public Python reference source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import warnings
from pathlib import Path

import mpmath
import numpy as np
import scipy

import pearson_py as pp
from pearson_py import PearsonType, __version__, from_moments
from pearson_py.tests.pdf_moment_helpers import (
    PDF_MOMENT_TOLERANCES,
    adaptive_pdf_moments,
    numerical_pdf_moments,
)
from pearson_py.tests.public_reference_cases import (
    PROBABILITIES,
    public_reference_cases,
    reference_raw_moments,
    reference_tail_points,
)

SAMPLE_SEED = 235
SAMPLE_SIZE = 64


def raw_moment_errors(law, case):
    """Require existence, sign and magnitude separately for every order."""
    errors = []
    for order, expected in enumerate(reference_raw_moments(case)):
        value = float(law.moment(order))
        if not math.isfinite(expected):
            if value != expected and not (math.isnan(value) and math.isnan(expected)):
                raise AssertionError(f"{case.name} order {order} expected {expected}, got {value}")
            errors.append("undefined" if math.isnan(expected) else "divergent")
        else:
            if not math.isfinite(value) or (order % 2 == 0 and value < 0):
                raise AssertionError(f"{case.name} order {order} invalid value {value}")
            errors.append(abs(value - expected) / max(1.0, abs(expected)))
    return errors


def case_errors(case):
    law = case.distribution()
    probabilities = np.asarray(PROBABILITIES)
    # Production quantiles identify probe locations, but expected densities
    # and probabilities come from the independent reference law at those x.
    x = law.ppf(probabilities)
    expected_pdf = np.asarray(case.reference.pdf(x))
    expected_cdf = np.asarray(case.reference.cdf(x))
    target_moments = np.asarray(case.target_moments)
    explicit_stats = np.asarray(law.stats(moments="mvsk")) + np.array([0, 0, 0, 3])
    reconstructed = from_moments(*case.target_moments)
    reconstructed_x = reconstructed.ppf(probabilities)
    reconstructed_probabilities = np.asarray(case.reference.cdf(reconstructed_x))
    if case.kind in {PearsonType.III, PearsonType.V, PearsonType.X, PearsonType.XI}:
        measured = adaptive_pdf_moments(law)
    else:
        measured = numerical_pdf_moments(law)
    target = np.array([1, *case.target_moments])
    pdf_moments = {
        key: abs(float(value) - expected)
        for key, value, expected in zip(PDF_MOMENT_TOLERANCES, measured, target, strict=True)
    }
    raw = raw_moment_errors(law, case)
    (left, cdf), (right, sf) = reference_tail_points(case)
    direct = np.array([law.cdf(left), law.sf(right)])
    log_direct = np.array([law.logcdf(left), law.logsf(right)])
    target_tails = np.array([cdf, sf])

    # The public explicit constructors all use inverse transform sampling.
    # Compare each seeded threshold event with the reference probability
    # rather than introducing Monte Carlo error into this numerical gate.
    samples = law.rvs(size=SAMPLE_SIZE, random_state=np.random.default_rng(SAMPLE_SEED))
    uniforms = np.random.default_rng(SAMPLE_SEED).uniform(size=SAMPLE_SIZE)
    if np.shape(samples) != uniforms.shape or not np.isfinite(samples).all():
        raise AssertionError(f"{case.name} invalid sample")
    mismatches = np.count_nonzero((samples[:, None] <= x) != (uniforms[:, None] <= expected_cdf))
    errors = {
        "sample_threshold_mismatches": int(mismatches),
        "direct_tail_relative": float(np.max(abs(direct / target_tails - 1))),
        "log_tail_absolute": float(np.max(abs(log_direct - np.log(target_tails)))),
        "raw_moment_scaled": max(error for error in raw if isinstance(error, float)),
        "pdf_relative": float(np.max(abs(law.pdf(x) - expected_pdf) / expected_pdf)),
        "cdf_absolute": float(np.max(abs(law.cdf(x) - expected_cdf))),
        "quantile_reference_probability": float(np.max(abs(expected_cdf - probabilities))),
        "reconstructed_quantile_reference_probability": float(
            np.max(abs(reconstructed_probabilities - probabilities))
        ),
        "cdf_sf_complement": float(np.max(abs(law.cdf(x) + law.sf(x) - 1))),
        "stats_scaled": float(
            np.max(abs(explicit_stats - target_moments) / np.maximum(1, abs(target_moments)))
        ),
    }
    if not all(math.isfinite(value) for value in [*errors.values(), *pdf_moments.values()]):
        raise ValueError(f"Nonfinite public reference validation result: {case.name}")
    return {
        "name": case.name,
        "family": case.kind.name,
        "provenance": case.provenance,
        "parameters": case.parameters,
        "tail_probes": {"left": left, "cdf": cdf, "right": right, "sf": sf},
        "raw_moment_scaled_errors_by_order": raw,
        "errors": errors,
        "pdf_moment_errors": pdf_moments,
    }


ACCURACY_BUDGETS = {
    "sample_threshold_mismatches": 0,
    "direct_tail_relative": 2e-10,
    "log_tail_absolute": 2e-10,
    "raw_moment_scaled": 2e-12,
    "pdf_relative": 2e-8,
    "cdf_absolute": 2e-10,
    "quantile_reference_probability": 2e-9,
    "reconstructed_quantile_reference_probability": 2e-8,
    "cdf_sf_complement": 2e-12,
    "stats_scaled": 2e-10,
}


def assert_case_accuracy(record):
    if set(record["errors"]) != set(ACCURACY_BUDGETS):
        raise AssertionError(f"{record['name']}: missing or unexpected validation metrics")
    if set(record["pdf_moment_errors"]) != set(PDF_MOMENT_TOLERANCES):
        raise AssertionError(f"{record['name']}: missing or unexpected PDF moment metrics")
    for name, value in record["errors"].items():
        if not math.isfinite(value) or value < 0 or value > ACCURACY_BUDGETS[name]:
            raise AssertionError(
                f"{record['name']}: {name}={value} exceeds {ACCURACY_BUDGETS[name]}"
            )
    for name, value in record["pdf_moment_errors"].items():
        if not math.isfinite(value) or value < 0 or value > PDF_MOMENT_TOLERANCES[name]:
            raise AssertionError(
                f"{record['name']}: PDF {name}={value} exceeds {PDF_MOMENT_TOLERANCES[name]}"
            )


def build_report():
    cases = public_reference_cases()
    records = []
    failures = []
    for case in cases:
        record = {"name": case.name, "family": case.kind.name, "parameters": case.parameters}
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            try:
                record = case_errors(case)
                assert_case_accuracy(record)
            except Exception as exc:
                record["failure"] = f"{type(exc).__name__}: {exc}"
            record["warnings"] = [f"{w.category.__name__}: {w.message}" for w in captured]
        if record["warnings"] or "failure" in record:
            failures.append(case.name)
        records.append(record)
    worst = {}
    for group, budgets in [
        ("errors", ACCURACY_BUDGETS),
        ("pdf_moment_errors", PDF_MOMENT_TOLERANCES),
    ]:
        complete = [r for r in records if group in r]
        if complete:
            worst[group] = {}
            for key in budgets:
                row = max(complete, key=lambda r: r[group][key])
                worst[group][key] = {"case": row["name"], "error": row[group][key]}
    source = Path(__file__).with_name("public_reference_cases.py")
    # In a wheel replay the installed runtime and the drivers have different roots.
    root = Path(pp.__file__).resolve().parent
    runtime = sorted(
        path for folder in [root, root / "types", root / "core"] for path in folder.glob("*.py")
    )
    hashes = {
        path.resolve().relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in runtime
    }
    for driver in (source, Path(__file__), source.with_name("pdf_moment_helpers.py")):
        hashes[f"tests/{driver.name}"] = hashlib.sha256(driver.read_bytes()).hexdigest()
    return {
        "schema_version": 2,
        "source_files_sha256": hashes,
        "budgets": {"errors": ACCURACY_BUDGETS, "pdf_moment_errors": PDF_MOMENT_TOLERANCES},
        "probabilities": list(PROBABILITIES),
        "sampling": {
            "seed": SAMPLE_SEED,
            "draws_per_case": SAMPLE_SIZE,
            "generator": "default_rng",
        },
        "worst_cases": worst,
        "failed_cases": failures,
        "reference_source": "Python-authored parameter grids; scipy.stats analytic standard families; independent mpmath raw moment, direct tail and Type IV formulas",
        "reference_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "case_count": len(records),
        "families": sorted({case.kind.name for case in cases}),
        "environment": {
            "python": platform.python_version(),
            "pearson_py": __version__,
            "mpmath": mpmath.__version__,
            "system": platform.system(),
            "machine": platform.machine(),
            "longdouble_fraction_bits": int(np.finfo(np.longdouble).nmant),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "status": "failed" if failures else "passed",
        "cases": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check fresh computations against numerical accuracy targets.",
    )
    args = parser.parse_args()
    report = build_report()
    if args.check and not report["failed_cases"]:
        print(
            f"Public Python reference validation passed: {report['case_count']} cases, {len(report['families'])} families."
        )
    else:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return int(bool(report["failed_cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
