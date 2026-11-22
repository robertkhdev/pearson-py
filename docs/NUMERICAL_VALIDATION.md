# Numerical validation

## Reference sources

`pearson_py/tests/public_reference_cases.py` defines 104 cases spanning all
13 implemented families using explicit shape/location/scale grids. Standard
families use analytic SciPy distributions as references. Pearson IV uses
independent 70-digit mpmath complex-gamma normalization, tangent-coordinate
CDF integration, and analytic moment recurrence. The production constructor
creates the object under test and does not supply the expected law.

`high_precision_oracles.py` supplies separate explicit 80-digit formulas for
curated difficult distributions. Symmetry, affine identities,
raw moment identities, and Student-t equivalence provide further checks.

## Accuracy gates

Constructor moments use Pearson kurtosis (beta2); public SciPy-style
`stats(moments="k")` uses excess kurtosis. Comparisons convert once at that
boundary. Public reference validation compares density, CDF, quantiles,
reconstructed distributions, complementary tails, declared statistics, and
independently recovered PDF moments with explicit accuracy targets.

The following bounds apply to absolute errors in PDF integration.

| Quantity | Maximum absolute error |
|---|---:|
| Density mass | `1e-6` |
| Mean | `1e-6` |
| Variance | `1e-5` |
| Skewness | `1e-4` |
| Pearson kurtosis | `1e-3` |

Other metric budgets are defined in `public_reference_validation.py` and are
checked against fresh reference calculations. Missing metrics, nonfinite
results, and errors beyond those requirements fail explicitly. No baseline is
silently substituted and no failing cases are removed from the cohort.
The suite separately tests moment existence where moments are
undefined or divergent.

## Independent density integration

Moment recovery integrates the public physical density; production analytic
moments are not substituted for an integral. Declared location and variance
may condition coordinates, while recovered values still come from density.

- Bounded beta PDFs use Gauss-Jacobi rules to handle endpoint singularities.
- Type VI uses per-moment-order beta-prime-to-beta integration weights, which
  account for slowly convergent high-order tails without changing tolerances.
- Type IV and VII use physical-coordinate adaptive quadrature independent of
  the production Type IV asinh kernel and normalizer.
- Other families use transformed Gaussian quadrature or adaptive integration
  as appropriate to their support.
- High-precision formulas independently check the density itself. Integrating
  a production density and comparing it with a separate formula are distinct
  forms of evidence.

Integration warnings and unresolved error estimates are investigated. A
construction failure or nonfinite value must not become a zero-error result.

## Float64 boundaries and Type IV

Bounded-beta quantile mapping checks representable support values. A precision
warning identifies an actual representability limit, including
`below_first_support_float`, `above_last_support_float`, or
`between_adjacent_support_floats`. Coordinate cancellation is repaired separately
from physical resolution; a family label alone is insufficient evidence of a
precision limit.

Type IV rejects shapes whose coordinate power overflows or whose coordinate
width cannot be resolved at its mode. Unreliable quadrature raises explicitly.
An unrepresentable physical quantile warns and returns signed infinity.
Logarithmic tail methods preserve values below ordinary probability underflow.
The benchmark recomputes independent reference checks from authored Python
stress cases.

## Reproduce the public checks

```bash
python -m pearson_py.tests.public_reference_validation --check
python -m pytest --cov=pearson_py --cov-report=term --cov-fail-under=75
python dev_scripts/source_inventory.py
python dev_scripts/check_documentation.py
```

The source distribution includes the validation suite. The wheel contains the
runtime library. The accuracy targets apply to the cases and parameter ranges
described above.
