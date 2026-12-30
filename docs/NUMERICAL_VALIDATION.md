# Numerical validation

See the [methods and taxonomy](RESEARCH_METHODS.md) for the model definitions
and the [versioned error tables](ACCURACY_0.2.0rc1_2026-12-30.md) for the
0.2.0rc1 results. The acceptance criteria below are fixed independently of
the observed maxima. The distribution checks are separate from the
[matched estimation experiment](ESTIMATION.md#matched-simulation).

For earlier measurements, use the source archive and environment matching
the [December 28 beta](ACCURACY_0.2.0b2_2026-12-28.md),
the [December 18 candidate](ACCURACY_0.2.0b2_2026-12-18.md) or the December 17
[documentation](ACCURACY_0.2.0b1_2026-12-17.md) and
[estimator](ACCURACY_0.2.0b1_2026-12-17_estimators.md) builds.

## Reproducing an installed build

Start in a new directory with the matching wheel and source archive.
Check their SHA-256 digests against the matching `SHA256SUMS`. In a fresh
Python 3.13 environment, install the wheel and mpmath. For the second
recorded run use NumPy 2.5.5, SciPy 1.18.1 and mpmath 1.4.1.

```sh
python -m pip install numpy==2.1.3 scipy==1.15.3 mpmath==1.3.0 ./pearson_py-0.2.0rc1-py3-none-any.whl
tar -xzf pearson_py-0.2.0rc1.tar.gz
python -I pearson_py-0.2.0rc1/dev_scripts/reproduce_study.py study
```

The [driver](../dev_scripts/reproduce_study.py) checks the installed
module inventory and file bytes against the source distribution before
loading its validation programs. It refuses an existing output directory.
`study/reproduction.json` identifies the installed files and the two
reports. Keep `public-reference.json` and `estimation.json` including any
failures. The process exits unsuccessfully for a failed numerical case or
an unexpected estimation result. Compare only runs with matching inputs
and record any environment changes before interpreting differences.

## Reading the error tables

Each family contributes eight explicit parameter sets. Family names refer
to the **input** family. For example, the IX row includes the error after
its moments select I. Each column reports a separate maximum, so the
entries in one row can come from different cases or probability levels.

For each grid probability `p`, let `x` be the explicit law's quantile
and `y` the quantile after construction from the reference moments.
`F` and `f` denote the reference CDF and density.

| Column | Error measured |
|---|---|
| PDF rel. | Absolute density difference at `x` divided by `f(x)` |
| CDF abs. | Absolute difference between the computed CDF and `F(x)` |
| PPF prob. and Rebuilt prob. | Absolute deviations of `F(x)` and `F(y)` from `p`, in probability units |
| CDF + SF | Absolute difference of the two computed tails' sum from one |
| Tail rel. and Log tail abs. | Relative probability error and absolute log error at the two independent physical probes |
| Statistics and Raw moments | Absolute difference divided by `max(1, abs(reference))` for the four Pearson statistics or finite raw moments of orders 0–12 |
| Mismatches | Count of disagreements in the 64 × 7 seeded threshold comparisons for a law |
| Integrated density | Absolute error of the mass and each of the four moments recovered by integrating the density |

For example, the largest relative density error on December 30 occurred
in `python_VIII_01` in both runs. Its beta shapes are 0.375, its center
is −1.375 and its half-width is 1.625. The observed error was about
`7.39e-11` at the evaluated quantiles against a limit of `2e-8`.
This result says little about relative error at an endpoint where the
density is infinite. A small quantile error in probability units can also
correspond to a large displacement in value units in a thinly populated tail.

### Regenerating the tables

Run the first two commands from the source root in each environment and keep
the outputs under distinct names. The two recorded runs use Python 3.13.5
on macOS ARM64. The NumPy, SciPy and mpmath versions are listed in each
table. To reproduce the dated document, pass the original reports in order.

```sh
version=$(python -c 'import scipy; print(scipy.__version__)')
python -m pearson_py.tests.public_reference_validation > "validation-$version.json"
python -m dev_scripts.render_accuracy --date 2026-12-30 \
    validation-1.15.3.json validation-1.18.1.json \
    --check docs/ACCURACY_0.2.0rc1_2026-12-30.md
```

For a fresh measurement, pass the actual run date and one or more reports,
omit `--check` and redirect standard output to a new Markdown file.
The renderer checks the source hashes, case identities, budgets, warnings,
raw moment orders and maxima before printing. It rejects failed reports.
Keep the complete JSON, including any failures, as the primary evidence.
Each report digest covers its original bytes. The shared source identifier
is SHA-256 over the UTF-8 bytes of
`json.dumps(report["source_files_sha256"], sort_keys=True)`.
It identifies the measured Python files, excluding packaging and prose.
Exact document comparison includes report digests and environment metadata.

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

## Benchmark checks

The [timing example](TUTORIALS.md#benchmarks) checks 51 combinations of law
and constructor. All families have explicit generator and `get_dist` cases.
Eleven cases use moments and seven fixed samples use each fitting interface
with the empirical variance convention. Construction checks family identity
and the four Pearson moments. Evaluation checks shape, finiteness and absolute
error at each point against `5e-11 + 5e-11 * abs(reference)`. Warnings fail
the affected measurement.

The standard cases use explicit SciPy laws, with scalar probability 0.37
and a grid from 0.01 through 0.99 before reflection. Several implementations
share that backend, so agreement primarily tests parameter mapping and
dispatch. Type IV uses a separate integral of `exp(-t) * cos(t)**6` for
`m=4, nu=1` with `x=tan(t)`. Both tails are integrated directly. Inverse
inputs come from reference probabilities and the expected answers are the
original coordinates. The broader reference and extreme-tail tests below
remain necessary.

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

## Sample fitting checks

`test_fitting.py` computes reference central sums with exact rational
arithmetic on small input arrays, including offsets near `1e15` and
rescalings by `1e100` and `1e-100`. The implementation removes a local
offset and scales by a power of two before computing the second through
fourth central moments. This keeps the shape ratios independent of the
variance convention.

Near the two-point boundary, the standardized observations `t` provide
a second expression for the gap. Expanding
`mean((t**2 - skewness*t - 1)**2)` gives `kurtosis - skewness**2 - 1`.
The fit uses the squared expression when the difference is at most
`sqrt(float64 epsilon) * kurtosis`. A gap smaller than one float64
spacing at the boundary raises `PrecisionError`.

Discrete samples with exactly specified frequencies test gamma and
exponential classification and reflection. Separate tests compare strict
support counts and the effect of adopting verified endpoints. These are
estimation checks in addition to the 104 distribution reference cases.

## Direct moments, tails and sampling

The source grid contains eight parameter combinations for each family.
The locations and scales vary by family. The JSON report records each
parameter set, both physical tail probes and their reference probabilities.
The grid uses probabilities 0.003, 0.025, 0.2, 0.5, 0.8, 0.975 and 0.997
for inverse checks.

| Operation | Acceptance criterion |
|---|---|
| Raw moments of order 0–12 | Absolute error divided by max(1, absolute reference) at most `2e-12` for finite values |
| Divergent and undefined moments | Exact signed infinity or NaN as specified by the family |
| Direct CDF and survival probability | Relative error at most `2e-10` at fixed physical probes |
| Log CDF and log survival probability | Absolute error at most `2e-10` at the same probes |
| Inverse transform sampling | Zero mismatches across 64 seeded draws and seven thresholds per law |

The 1,352 raw moment checks include 1,156 finite values, 160 divergent values
and 36 undefined odd moments. Reference calculations use 80-digit unit-law
formulas followed by a binomial shift. For Type IV the reference uses its
unshifted recurrence. Separate density integration checks the first four
moments. Direct tails use high-precision beta, gamma and error functions
or angular integration for Type IV. The physical tail probes are fixed
independently of the package quantile calculations.

The sampling check generates two matching streams with `default_rng(235)`.
It compares each simulated threshold event with the uniform draw falling
below the independent CDF at that threshold. This tests the current inverse
transform algorithm. Additional tests compare bounded draws with the exact
Beta(1, 0.05) inverse on [−1, 0].

### Calculation of raw moments

Write the Pearson equation as `(Q f)' = (h - d x) f`, with
`Q = a + b x + c x²`. When the boundary term vanishes, integration by parts gives

    (d - r c) M[r+1] = (h + r b) M[r] + r a M[r-1].

The library applies the affine transformation to the coefficients first.
It clears their common binary denominator and keeps integer numerators
and denominators until the final float conversion. This avoids cancellation
from shifting large powers and needs no platform-specific extended precision.
The recurrence normally uses the stored parameters. Near a classification
boundary, the reconstructed law can differ slightly from the requested moments.
Larger orders also increase the cost of exact intermediate arithmetic.

For Types IV and VI built from skewness `s` and Pearson kurtosis `k`, the
exclusive cutoff is `L = 3 + 2*(k+3)/(2*k-3*s**2-6)`. It increases with
absolute skewness and decreases with kurtosis. The library evaluates the two
extreme corners of the adjacent-float interval with rational arithmetic.
Type VII uses zero skewness. Type V recovers its cutoff from skewness alone
with 80 decimal digits. An integer inside the interval triggers the
[precision policy](API_REFERENCE.md#raw-moments-and-sampling) before the
recurrence runs. Explicit shapes retain the exact strict inequality.

When a finite order is so close to the cutoff that computing `L - n` would
lose half the significant bits, the library forms the kernel directly from
the input moments. With `c = 1` in mean-centered coordinates, `d = L - 1`,
`a = (L - 2)*var` and `b = s*sqrt(var)*(L - 3)/2`. The kernel is then shifted
to the requested mean. The precision switch does not affect existence.

The regression suite generates 93 zero denominators for orders 5–10 with
integer arithmetic and perturbs kurtosis in both directions by `1e-8`.
It also probes six successive floats in each direction, checking finite
results against a 70-digit standardized recurrence and a binomial shift.
Separate tests cover one-step changes to explicit shapes, reflection,
array parameters, serialization and overflow of a finite moment.

The Type IV inverse uses a dense ODE solution to propose quantiles. If the
solver encounters invalid arithmetic or returns a nonfinite trajectory,
the library uses direct quadrature and a bracketed root search. Tests force
an invalid solver step and check both tails after the fallback.

### Additional stress cases

`test_research_numerics.py` checks 72 standardized laws on and around
the gamma boundary for skewness from `1e-5` to 1 and kurtosis offsets
of 0 and ±`1e-8`, ±`1e-6`, ±`1e-4` and ±`1e-2`. It independently
checks shifted and reflected moments, finite moments near divergence,
gamma densities through shape `1e32`, concentrated beta densities just below
the gamma boundary, and Type IV normalization and tails
at six shapes from the next float above 0.5 through 0.6. Type IV cases
include both signs of the skew parameter and separate log probabilities
near and below ordinary float64 underflow. These tests run under pytest
and supplement the fixed 104-case report.

The [numerical limit tests](../pearson_py/tests/test_numerical_limits.py)
also compare concentrated beta probabilities with an independent 70-digit
density integral. For two beta shapes of at least one million, the library
uses checked integration with the linear terms of the log density cancelled
analytically. Quantile inversion in this range searches the representable
physical coordinates and can take considerably longer than an ordinary
inverse beta call.

Gamma and beta-prime log tails use the physical input and scale when the
standardized coordinate underflows. For tiny probabilities the implementation
factors out the density at the integration boundary before quadrature.
Tests use independent incomplete gamma and beta formulas, limiting power
laws, and the identity `logsf(x) = -x` for a unit exponential.

## Additional tail checks in 0.2.0rc1

Run `python -m pytest pearson_py/tests/test_tail_audit.py` from the
source tree. This [test module](../pearson_py/tests/test_tail_audit.py)
compares each family with 90-digit mpmath calculations at three scales.
The grid checks density, log density, both probabilities and their logs.
For a smaller tail of at least `1e-300`, its independently calculated
probability is inverted and compared with the original physical input.
The Type IV grid uses the exact truncated exponential angle law at
`m=1`. The separate reference study covers other Type IV shapes.

The relative tolerances are `2e-10` for densities and probabilities
and `2e-8` for inverses, with an absolute floor of `5e-323` for
subnormal outputs. Log values use the larger of `2e-10` absolute and
`1e-12` relative. These checks supplement the versioned tables without
changing their acceptance criteria. They cover sampled inputs and do
not bound errors everywhere in the parameter space.

Inverse gamma swaps the two gamma tails. The Student t calculation uses
the incomplete beta function in the smaller tail and log odds when
squaring a distance would overflow. Beta-prime quantiles use reciprocal
symmetry to avoid rounding a beta coordinate to one. Scaled integration
and root finding can be slower for concentrated beta-prime shapes.
A log probability can remain finite even if the corresponding ordinary
probability rounds to zero. Extremely small quantiles may still round to
a support endpoint after applying the physical scale and location.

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

The [endpoint-relative API](API_REFERENCE.md#endpoint-relative-quantiles)
retains a physical offset from the nearer endpoint before the final addition
or subtraction. For normalized distance `t`, lower-side coordinates use
`I_t(a,b)` for the CDF and upper-side coordinates use `I_t(b,a)` for the
survival probability. The forward evaluator uses the retained offset and
the receiving shapes. It computes the larger probability from the smaller.

When the unit inverse underflows, the leading term of the incomplete beta
integral gives `log(t) = (log(p) + log(a B(a,b))) / a` with shapes ordered
from the chosen endpoint. The code checks that both `t` and `b*t` are below
`exp(-36)` before using this approximation. Failure to resolve the smaller
tail within `min(1e-10, 1e-6 * min(q, 1-q))` raises `PrecisionError`.

The endpoint tests use power laws, the arcsine distribution and the
Beta(2, 2) polynomial to check physical units, both tails and log offsets.
They also check mixed parameter arrays, endpoint probabilities, serialization,
a changed receiving distribution and failure of an inverse proposal.

Type IV rejects shapes whose coordinate power overflows or whose coordinate
width cannot be resolved at its mode. Unreliable quadrature raises explicitly.
An unrepresentable physical quantile warns and returns signed infinity.
Logarithmic tail methods preserve values below ordinary probability underflow.
The benchmark recomputes independent reference checks from authored Python
stress cases.

## Reproduce the public checks

```bash
python -m pearson_py.tests.public_reference_validation --check
python -m pearson_py.tests.public_reference_validation > validation.json
python -m pytest --cov=pearson_py --cov-report=term --cov-fail-under=75
python dev_scripts/source_inventory.py
python dev_scripts/check_documentation.py
```

The structured report uses schema version 2. It records the software
environment, source hashes, budgets, per-case results and worst errors.
The command returns a nonzero exit status for a failed case or a warning
and retains subsequent cases in the report. Keep the report with the
revision identifier and built archive hashes for the study.

The source distribution includes the validation suite. The wheel contains the
runtime library. The accuracy targets apply to the cases and parameter ranges
described above.
