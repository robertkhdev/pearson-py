# Contributing

Use Python >=3.11 and an isolated environment. Install a source checkout with
`python -m pip install -e ".[dev,examples]" "numpy==2.1.3" "ruff==0.14.14"`
to reproduce the CI quality checks. NumPy 2.1.3 supplies type declarations
that mypy can read at the supported Python 3.11 minimum. The runtime test
matrix exercises the other supported dependency combinations.

## Validation

```bash
python -m pytest --cov=pearson_py --cov-report=term --cov-fail-under=75
python -m ruff check .
python -m ruff format --check .
python -m mypy pearson_py
python -m pearson_py.tests.public_reference_validation --check
python dev_scripts/source_inventory.py
python dev_scripts/check_documentation.py
python -m build
python -m twine check dist/*
python dev_scripts/audit_public_artifacts.py dist/*
```

Use `HYPOTHESIS_PROFILE=ci` for reproducible property tests. Run targeted
regressions during development and the full configured suite for a release.
Coverage has a 75% statement floor; test counts and coverage do not establish
accuracy outside documented cases.

For a numerical fix, preserve a minimal failing example, compare with an
independent reference, exercise both scalar and array paths, and cover relevant
support/shape boundaries. Constructor inputs use Pearson kurtosis; public
`stats("k")` uses excess kurtosis. Keep conversions explicit.

Include the numerical reason for any change to a tolerance. Tests must write generated
artifacts to temporary directories and must not silently import another checkout.

## Artifact and documentation checks

For a new numerical snapshot, keep each full report and follow the
[table generation procedure](docs/NUMERICAL_VALIDATION.md#regenerating-the-tables).
Use a new dated filename and update the documentation links. Check the
project title, author, version, license and repository in [CITATION.cff](CITATION.cff)
against the package metadata. Validate the YAML against the
[Citation File Format 1.2.0 schema](https://raw.githubusercontent.com/citation-file-format/citation-file-format/1.2.0/schema.json).
Add a release date or archival identifier only when it has been assigned.

`dev_scripts/smoke_installed.py` is run from outside the tree after installing
the built wheel. `dev_scripts/check_documentation.py` executes maintained Python
fences and notebook code cells; plotting uses a noninteractive backend. A
missing optional plotting dependency is reported as a validation failure.

Benchmark timings should include Python/NumPy/SciPy/platform metadata, sample
sizes, and warm/cold cache behavior. Treat observed speed as workload-specific.

Use [https://github.com/robertkhdev/pearson-py/issues](https://github.com/robertkhdev/pearson-py/issues) for a minimal reproduction or propose a
reviewable pull request.

List new source files in `PUBLIC_SOURCE_FILES.json`. Run
`python dev_scripts/source_inventory.py --write-manifest` to update
`MANIFEST.in`, then run the artifact checks above.
