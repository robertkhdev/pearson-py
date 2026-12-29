"""Render checked schema 2 reports as Markdown. Run with python -m dev_scripts.render_accuracy."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import date
from pathlib import Path

import pearson_py as pp
from pearson_py.tests import public_reference_validation as validation
from pearson_py.tests.pdf_moment_helpers import PDF_MOMENT_TOLERANCES

TABLES = (
    (
        "Values and inverses",
        "errors",
        {
            "pdf_relative": "PDF rel.",
            "cdf_absolute": "CDF abs.",
            "quantile_reference_probability": "PPF prob.",
            "reconstructed_quantile_reference_probability": "Rebuilt prob.",
            "cdf_sf_complement": "CDF + SF",
        },
    ),
    (
        "Tails, moments and draws",
        "errors",
        {
            "direct_tail_relative": "Tail rel.",
            "log_tail_absolute": "Log tail abs.",
            "stats_scaled": "Statistics",
            "raw_moment_scaled": "Raw moments",
            "sample_threshold_mismatches": "Mismatches",
        },
    ),
    (
        "Integrated density",
        "pdf_moment_errors",
        {
            "mass": "Mass",
            "mean": "Mean",
            "var": "Variance",
            "skew": "Skewness",
            "kurt": "Kurtosis",
        },
    ),
)


def source_hashes():
    root = Path(pp.__file__).resolve().parent
    files = [p for base in (root, root / "core", root / "types") for p in base.glob("*.py")]
    files += [
        root / "tests" / f"{name}.py"
        for name in ("public_reference_cases", "public_reference_validation", "pdf_moment_helpers")
    ]
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    }


def check_report(report, sources):
    """Require the same cases, build and gates before presenting a successful run."""
    cases = validation.public_reference_cases()
    expected = {
        "schema_version": 2,
        "case_count": len(cases),
        "families": sorted({c.kind.name for c in cases}),
        "status": "passed",
        "failed_cases": [],
        "budgets": {
            "errors": validation.ACCURACY_BUDGETS,
            "pdf_moment_errors": PDF_MOMENT_TOLERANCES,
        },
        "sampling": {
            "seed": validation.SAMPLE_SEED,
            "draws_per_case": validation.SAMPLE_SIZE,
            "generator": "default_rng",
        },
        "probabilities": list(validation.PROBABILITIES),
        "source_files_sha256": sources,
        "reference_source_sha256": sources["tests/public_reference_cases.py"],
    }
    for field, value in expected.items():
        if report.get(field) != value:
            raise ValueError(f"Failed or incompatible report field {field}")
    if report["environment"]["pearson_py"] != pp.__version__:
        raise ValueError("Report version differs from the imported package")
    rows = report["cases"]
    for case, row in zip(cases, rows, strict=True):
        if (
            row["name"] != case.name
            or row["family"] != case.kind.name
            or row["parameters"] != case.parameters
            or row["provenance"] != case.provenance
            or row["warnings"] != []
            or "failure" in row
        ):
            raise ValueError(f"Missing, changed or unsuccessful case {case.name}")
        validation.assert_case_accuracy(row)
        for group in expected["budgets"]:
            if any(type(x) not in (int, float) for x in row[group].values()):
                raise ValueError(f"Invalid measurement for {case.name}")
        # The summary maximum alone would hide dropped or mislabeled orders.
        finite = []
        for value, target in zip(
            row["raw_moment_scaled_errors_by_order"],
            validation.reference_raw_moments(case),
            strict=True,
        ):
            if math.isfinite(target):
                if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid raw moment error for {case.name}")
                finite.append(value)
            elif value != ("undefined" if math.isnan(target) else "divergent"):
                raise ValueError(f"Wrong moment existence for {case.name}")
        if max(finite) != row["errors"]["raw_moment_scaled"]:
            raise ValueError(f"Inconsistent raw moment maximum for {case.name}")
        probes = row["tail_probes"]
        if not (
            -math.inf < probes["left"] < probes["right"] < math.inf
            and 0 < probes["cdf"] < 1
            and 0 < probes["sf"] < 1
        ):
            raise ValueError(f"Invalid tail probes for {case.name}")
    for group, metrics in expected["budgets"].items():
        for metric in metrics:
            worst = max(rows, key=lambda r: r[group][metric])
            if report["worst_cases"][group][metric] != {
                "case": worst["name"],
                "error": worst[group][metric],
            }:
                raise ValueError(f"Inconsistent maximum for {metric}")


def number(value):
    return f"{value:.3e}" if value else "0"


def tables(report):
    rows = report["cases"]
    for title, group, metrics in TABLES:
        yield f"### {title}"
        yield ""
        yield "| Family | " + " | ".join(metrics.values()) + " |"
        yield "|---|" + "---:|" * len(metrics)
        budget = report["budgets"][group]
        yield "| **Limit** | " + " | ".join(f"{budget[k]:g}" for k in metrics) + " |"
        for kind in pp.PearsonType:
            subset = [r[group] for r in rows if r["family"] == kind.name]
            values = (number(max(r[k] for r in subset)) for k in metrics)
            yield f"| {kind.name} | " + " | ".join(values) + " |"
        worst = report["worst_cases"][group]
        names = (
            worst[k]["case"].removeprefix("python_") if worst[k]["error"] else "All zero"
            for k in metrics
        )
        yield "| Worst case | " + " | ".join(names) + " |"
        yield ""


def render(paths, measured):
    sources = source_hashes()
    identity = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    cases = validation.public_reference_cases()
    lines = [
        f"# Numerical errors for pearson-py {pp.__version__} · {measured.isoformat()}",
        "",
        f"Each run passed all {len(cases)} explicit laws across {len(pp.PearsonType)} families with no warnings.",
        "Each cell is the largest error for that family. The limit applies to each individual",
        "measurement before rounding. The last row names the first case attaining the overall",
        "maximum in grid order, omitting the common `python_` prefix.",
        "",
        "These are local measurements on the specified grid. The package version alone",
        "does not identify this build. The SHA-256 of the sorted source hash map is",
        f"`{identity}`.",
        "",
        "See [metric definitions and reproduction](NUMERICAL_VALIDATION.md#reading-the-error-tables)",
        "and the [parameter grid](../pearson_py/tests/public_reference_cases.py).",
        "",
    ]
    seen = set()
    for index, path in enumerate(paths, 1):
        data = path.read_bytes()
        report = json.loads(data)
        check_report(report, sources)
        env = report["environment"]
        label = json.dumps(env, sort_keys=True)
        if label in seen:
            raise ValueError("Duplicate environment")
        seen.add(label)
        lines.extend(
            [
                f"## Run {index} · SciPy {env['scipy']} and NumPy {env['numpy']}",
                "",
                f"Python {env['python']}, mpmath {env['mpmath']}, {env['system']} {env['machine']},",
                f"{env['longdouble_fraction_bits']} fraction bits in NumPy long double.",
                f"Report SHA-256 `{hashlib.sha256(data).hexdigest()}`.",
                "",
                *tables(report),
            ]
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument(
        "--date", type=date.fromisoformat, required=True, help="Measurement date (YYYY-MM-DD)"
    )
    parser.add_argument("--check", type=Path, help="Compare with an existing Markdown table")
    args = parser.parse_args()
    try:
        content = render(args.reports, args.date)
        if args.check:
            if args.check.read_text(encoding="utf-8") != content:
                parser.error("The checked table differs from the supplied reports")
        else:
            print(content, end="")
    except (AssertionError, KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
