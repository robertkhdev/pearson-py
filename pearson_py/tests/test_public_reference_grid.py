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
