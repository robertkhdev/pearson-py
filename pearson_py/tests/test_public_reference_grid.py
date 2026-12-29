"""Numerical validation against source-defined probability laws."""

import numpy as np
import pytest

from pearson_py import PearsonType
from pearson_py.tests.public_reference_cases import public_reference_cases
from pearson_py.tests.public_reference_validation import assert_case_accuracy, case_errors

pytestmark = [pytest.mark.reference, pytest.mark.numerical]


@pytest.mark.parametrize("case", public_reference_cases(), ids=lambda case: case.name)
def test_python_generated_reference_grid(case):
    assert_case_accuracy(case_errors(case))


def test_public_reference_population_is_complete_and_finite():
    cases = public_reference_cases()
    assert len(cases) == 104
    assert len({case.name for case in cases}) == 104
    assert len({(case.kind, tuple(sorted(case.parameters.items()))) for case in cases}) == 104
    assert {case.kind for case in cases} == set(PearsonType)
    assert all(np.all(np.isfinite(case.target_moments)) for case in cases)
    assert all(case.provenance for case in cases)


def test_reference_generation_uses_in_memory_formulas(monkeypatch):
    from pathlib import Path

    def reject_read(*args, **kwargs):
        raise AssertionError("Case generation unexpectedly opened a file")

    monkeypatch.setattr(Path, "open", reject_read)
    public_reference_cases.cache_clear()
    cases = public_reference_cases()
    assert len(cases) == 104
    assert all(np.all(np.isfinite(case.target_moments)) for case in cases)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, 0.1])
def test_public_accuracy_gate_rejects_invalid_and_inaccurate_results(bad):
    from pearson_py.tests.pdf_moment_helpers import PDF_MOMENT_TOLERANCES
    from pearson_py.tests.public_reference_validation import ACCURACY_BUDGETS

    record = {
        "name": "synthetic",
        "errors": dict.fromkeys(ACCURACY_BUDGETS, 0.0),
        "pdf_moment_errors": dict.fromkeys(PDF_MOMENT_TOLERANCES, 0.0),
    }
    record["errors"]["cdf_absolute"] = bad
    with pytest.raises(AssertionError):
        assert_case_accuracy(record)


def test_public_accuracy_gate_rejects_missing_coverage():
    with pytest.raises(AssertionError, match="metrics"):
        assert_case_accuracy({"name": "synthetic", "errors": {}, "pdf_moment_errors": {}})


def test_report_retains_warning_failure_and_subsequent_cases(monkeypatch):
    import json
    import warnings

    import pearson_py.tests.public_reference_validation as validator

    cases = public_reference_cases()[:3]
    monkeypatch.setattr(validator, "public_reference_cases", lambda: cases)
    original = validator.case_errors

    def synthetic(case):
        if case is cases[0]:
            raise ArithmeticError("synthetic error")
        if case is cases[1]:
            warnings.warn("synthetic warning", RuntimeWarning, stacklevel=2)
        return original(case)

    monkeypatch.setattr(validator, "case_errors", synthetic)
    report = validator.build_report()
    assert report["status"] == "failed"
    assert report["failed_cases"] == [case.name for case in cases[:2]]
    failure, warning, passed = report["cases"]
    assert failure["failure"] == "ArithmeticError: synthetic error"
    assert warning["warnings"] == ["RuntimeWarning: synthetic warning"]
    assert passed["warnings"] == [] and "failure" not in passed
    json.dumps(report, allow_nan=False)


def test_raw_moment_reference_existence_counts():
    from pearson_py.tests.public_reference_cases import reference_raw_moments

    moments = np.array([reference_raw_moments(case) for case in public_reference_cases()])
    assert moments.shape == (104, 13)
    assert np.isfinite(moments).sum() == 1156
    assert np.isposinf(moments).sum() == 160
    assert np.isnan(moments).sum() == 36
