"""Test the identity and completeness checks behind the published error tables."""

import copy
import json
from datetime import date

import numpy as np
import pytest

from dev_scripts import render_accuracy as renderer
from pearson_py import PearsonType, from_moments
from pearson_py.tests import public_reference_validation as validation

pytestmark = [pytest.mark.generated, pytest.mark.reference]


@pytest.fixture(scope="module")
def small_grid_and_report():
    # Keep a real case for every family while avoiding a second full numerical sweep.
    grid = validation.public_reference_cases()
    cases = [next(c for c in grid if c.kind == kind) for kind in PearsonType]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(validation, "public_reference_cases", lambda: cases)
        report = validation.build_report()
        assert report["status"] == "passed"
        return cases, report


@pytest.fixture
def sample_report(monkeypatch, small_grid_and_report):
    cases, report = small_grid_and_report
    monkeypatch.setattr(validation, "public_reference_cases", lambda: cases)
    return report


def test_renderer_covers_the_entire_metric_contract(sample_report, tmp_path):
    path = tmp_path / "validation.json"
    path.write_text(json.dumps(sample_report))
    text = renderer.render([path], date(2026, 12, 17))
    for group, limits in sample_report["budgets"].items():
        keys = [k for _, name, table in renderer.TABLES if name == group for k in table]
        assert sorted(keys) == sorted(limits)
    for kind in PearsonType:
        assert text.count(f"| {kind.name} |") == 3
    worst = sample_report["worst_cases"]["errors"]["pdf_relative"]
    assert worst["case"].removeprefix("python_") in text
    assert renderer.number(worst["error"]) in text
    with pytest.raises(ValueError, match="Duplicate environment"):
        renderer.render([path, path], date(2026, 12, 17))


@pytest.mark.parametrize(
    "path,value",
    [
        (("status",), "failed"),
        (("failed_cases",), ["python_I_00"]),
        (("source_files_sha256", "api.py"), "stale"),
        (("environment", "pearson_py"), "other"),
        (("probabilities", 0), 0.5),
        (("sampling", "seed"), 0),
        (("budgets", "errors", "pdf_relative"), 1.0),
        (("cases", 1, "name"), "python_NORMAL_00"),
        (("cases", 1, "parameters", "a"), 20.0),
        (("cases", 0, "warnings"), ["unresolved integral"]),
        (("cases", 0, "failure"), "construction failed"),
        (("cases", 0, "errors", "cdf_absolute"), float("nan")),
        (("cases", 0, "errors", "sample_threshold_mismatches"), False),
        (("cases", 0, "errors", "pdf_relative"), 0.1),
        (("cases", 0, "tail_probes", "sf"), 0),
        (("cases", 0, "raw_moment_scaled_errors_by_order", 4), "divergent"),
        (("cases", 0, "raw_moment_scaled_errors_by_order", 2), 1.0),
        (("worst_cases", "errors", "log_tail_absolute", "case"), "wrong"),
    ],
)
def test_invalid_evidence_cannot_produce_a_passing_table(sample_report, path, value):
    report = copy.deepcopy(sample_report)
    obj = report
    for field in path[:-1]:
        obj = obj[field]
    obj[path[-1]] = value
    with pytest.raises((ValueError, AssertionError)):
        renderer.check_report(report, renderer.source_hashes())


def test_incomplete_report_is_rejected(sample_report):
    report = copy.deepcopy(sample_report)
    report["cases"].pop()
    with pytest.raises(ValueError):
        renderer.check_report(report, renderer.source_hashes())


@pytest.mark.parametrize(
    "explicit,recovered",
    [
        (PearsonType.IX, PearsonType.I),
        (PearsonType.XI, PearsonType.VI),
        (PearsonType.XII, PearsonType.I),
    ],
)
def test_explicit_family_equivalences(explicit, recovered):
    grid = [c for c in validation.public_reference_cases() if c.kind == explicit]
    assert len(grid) == 8
    for case in grid:
        law = from_moments(*case.target_moments)
        assert law.kind is recovered
        np.testing.assert_allclose(law.support(), case.reference.support(), atol=1e-12, rtol=1e-12)
        q = np.array([0.025, 0.5, 0.975])
        np.testing.assert_allclose(law.cdf(case.reference.ppf(q)), q, rtol=0, atol=2e-12)
