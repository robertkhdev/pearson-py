# Pearson Distribution System (`pearson_py`)

A beta research implementation of Pearson continuous distributions, with a
consistent SciPy frozen-distribution interface.

## Install from source

For the [0.2.0b2 prerelease](https://github.com/robertkhdev/pearson-py/releases/tag/v0.2.0b2),
start in the extracted source distribution.
The [repository](https://github.com/robertkhdev/pearson-py) may be at a
different revision.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Requires Python >= 3.11, NumPy >= 1.26, and SciPy >= 1.15. CI targets Python
3.11–3.13 with compatible minimum and current dependencies on Linux and macOS.
The source repository is `robertkhdev/pearson-py`. A PyPI release has not been
established; install this release from source.

## Quick start

```python
import numpy as np
from pearson_py import classify_type, from_moments

# Inputs are positional: mean, variance, skewness, Pearson kurtosis (beta2).
dist = from_moments(0.0, 1.0, 0.5, 4.0)
print(classify_type(0.0, 1.0, 0.5, 4.0).name)
q = np.array([0.05, 0.5, 0.95])
print(dist.ppf(q))
np.testing.assert_allclose(dist.cdf(dist.ppf(q)), q, atol=1e-9)
print(dist.rvs(size=5, random_state=42))

# SciPy-style statistics return EXCESS kurtosis. Moment input uses Pearson's.
normal = from_moments(0.0, 1.0, 0.0, 3.0)
assert normal.stats(moments="k") == 0.0
assert normal.moment(4) == 3.0
```

## Scope and numerical limits

- Implementations cover Types 0–XII. Moment classification reaches
  0/I/II/III/IV/V/VI/VII/VIII/X; construct IX/XI/XII explicitly with `get_dist`.
- Public distributions provide `pdf`, `logpdf`, `cdf`, `sf`, `ppf`, `isf`,
  `rvs`, `stats`, `moment`, `support`, and related frozen-style methods.
- Moment inputs must be finite, variance positive, and the moment combination
  feasible. Some feasible extreme shapes exceed float64 precision.
- Type IV uses normalized quadrature and checked inversion. Its CDF, quantiles,
  and sampling can cost much more than standard SciPy families. See the
  reproducible [benchmark](docs/examples/benchmark_type4_iv.py).
- Bounded beta endpoint quantiles may exceed float64 support resolution and
  emit explicit precision warnings. Near-divergent high moments require
  independent convergence evidence.
- `fit` selects a family by ordinary moments by default. Its variance uses
  divisor n−1. Select `convention="empirical"` for divisor n.
- [Maximum likelihood and L-moment estimation](docs/ESTIMATION.md) support
  nine specified families. Use `family=PearsonType.…` and supply known
  endpoints where required. The estimator study reports inadmissible fits
  and support exclusions alongside parameter errors.
- [`fit_with_diagnostics`](docs/USER_GUIDE.md#fit-observed-data) reports
  the family, estimator-specific diagnostics and counts outside the fitted support.
  A moment fit can exclude observations even when it matches all four targets.

This beta is intended for research with validation appropriate to the application.
The [numerical validation guide](docs/NUMERICAL_VALIDATION.md) gives the accuracy
targets, reference formulas, and known limits for extreme parameters.
The [methods and taxonomy](docs/RESEARCH_METHODS.md) explain the equations,
family selection and support conventions. The
[December 28 error tables](docs/ACCURACY_0.2.0b2_2026-12-28.md) report
the errors measured on the 104-case grid for two dependency sets.
The [installed-package procedure](docs/NUMERICAL_VALIDATION.md#reproducing-an-installed-build)
repeats both the numerical grid and the matched estimation study.

## Citing the software

The [citation file](CITATION.cff) gives the project credit and repository.
Include the archive SHA-256 or exact revision alongside the version.

> Robert Hammond. *pearson-py: Pearson Distribution System*.
> [Version 0.2.0b2](https://github.com/robertkhdev/pearson-py/releases/tag/v0.2.0b2)
> (software prerelease).

Append the identifier of the build you used. For an analysis, also record
Python, NumPy and SciPy versions, the family and parameterization, moment
convention and random generator and seed when applicable. Preserve the raw
validation report and any additional checks on your working range.

## Documentation and development

Start with the [user guide](docs/USER_GUIDE.md),
[API reference](docs/API_REFERENCE.md), or
[executable notebook](docs/examples/quickstart_guide.ipynb).
See [migration notes](MIGRATION.md) for the corrected kurtosis contract,
[contributor instructions](CONTRIBUTING.md), and [changelog](CHANGELOG.md).

```bash
python -m pip install -e ".[dev,examples]" "numpy==2.1.3" "ruff==0.14.14"
python -m pytest --cov=pearson_py --cov-report=term --cov-fail-under=75
python -m ruff check .
python -m ruff format --check .
python -m mypy pearson_py
python -m pearson_py.tests.public_reference_validation --check
python dev_scripts/source_inventory.py
python dev_scripts/check_documentation.py
```

## License

Project code is offered under the [MIT license](LICENSE). See the
[third-party notices](THIRD_PARTY_NOTICES.md) for dependencies and references.
