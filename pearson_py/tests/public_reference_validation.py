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
from pathlib import Path

import numpy as np
import scipy

from pearson_py import PearsonType, from_moments
from pearson_py.tests.pdf_moment_helpers import (
    PDF_MOMENT_TOLERANCES,
    adaptive_pdf_moments,
    numerical_pdf_moments,
)
from pearson_py.tests.public_reference_cases import PROBABILITIES, public_reference_cases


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
    errors = {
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
        "errors": errors,
        "pdf_moment_errors": pdf_moments,
    }


ACCURACY_BUDGETS = {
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
    for case in cases:
        record = case_errors(case)
        assert_case_accuracy(record)
        records.append(record)
    source = Path(__file__).with_name("public_reference_cases.py")
    return {
        "schema_version": 1,
        "reference_source": "Python-authored parameter grids; scipy.stats analytic standard families; independent mpmath Type IV formulas",
        "reference_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "case_count": len(records),
        "families": sorted({case.kind.name for case in cases}),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "status": "passed",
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
    if args.check:
        print(
            f"Public Python reference validation passed: {report['case_count']} cases, {len(report['families'])} families."
        )
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
