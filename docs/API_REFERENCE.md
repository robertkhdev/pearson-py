# API reference

## Main functions

```python
from pearson_py import PearsonType, classify_type, fit, from_moments, get_dist

kind = classify_type(0.0, 1.0, 0.0, 3.0)
assert kind is PearsonType.NORMAL
dist = from_moments(0.0, 1.0, 0.0, 3.0)
assert dist.moment(4) == 3.0
```

| Function | Signature | Behavior |
|---|---|---|
| `classify_type` | `(mean, var, skew, kurt, *, tol=1e-8)` | Classify moments; `kurt` is Pearson beta2 |
| `from_moments` | `(mean, var, skew, kurt, /, bounds=None, *, adopt_bounds=False)` | Construct from Pearson moments |
| `fit` | `(data, /, method="MM", *, family=None, bounds=None, convention="sample", adopt_bounds=False)` | Return a fitted law |
| `fit_with_diagnostics` | Same arguments as `fit` | Return a `FitResult` containing the law and its diagnostics |
| `get_dist` | `(ptype, /, **params)` | Construct an explicit Pearson family |

Pass the four moments positionally to `from_moments`. The classifier also
accepts them by keyword. Use Pearson kurtosis (3 for a normal distribution).
Inputs must be finite, with positive variance and `kurt > 1 + skew**2`.
The classifier reaches 0/I/II/III/IV/V/VI/VII/VIII/X. Use `get_dist` for
IX/XI/XII. The comparison tolerance `tol` must be a finite positive real
scalar. The default `1e-8` also sets the half-width of the uniform recovery
band around symmetric kurtosis 1.8 in `from_moments`.
See the [classification equations](RESEARCH_METHODS.md#classification-and-recovery)
for the order of the tests and the reflected cases.

### Support verification for MM

The `bounds` pair checks the support implied by the four moments. Each
finite endpoint must agree within `1e-4` standard deviations. Infinite
endpoints must agree in sign. Malformed bounds raise `ValueError` and a
mismatch raises `MomentDomainError`. Verification leaves the law unchanged.

Only Type I accepts `adopt_bounds=True` with an explicit pair. After the
same check, the fitted beta keeps its shapes and uses the supplied lower
endpoint and width. This can change the mean and variance. Neither option
truncates the distribution or forces coverage of the sample.

### Method of moments

Use a one-dimensional array of finite real numbers with at least three
distinct values. Inputs with fewer than two observations, masked values or
nonfinite data raise `ValueError`. Constant and two-point samples raise
`MomentDomainError`. A variance outside float64 range or an unresolved
gap above the two-point boundary raises `PrecisionError`. Do not pass `family` for MM.

Let `m_j = sum((x_i - mean)**j) / n`. Both conventions target the sample
mean, skewness `m_3 / m_2**1.5` and **Pearson** kurtosis `m_4 / m_2**2`.
The variance convention is independent of these shape ratios.

| `convention` | Variance target | Variance for [1, 2, 3] |
|---|---|---|
| `"sample"` (default) | `n * m_2 / (n - 1)` | 1 |
| `"empirical"` | `m_2` | 2/3 |

### Fit diagnostics

`FitResult` unpacks as `law, diagnostics`. The same objects are available
as `.distribution` and `.diagnostics`. MM returns an immutable `FitDiagnostics`
record without the observation array. See [family-specific diagnostics](ESTIMATION.md#reading-the-result)
for MLE and LMOM.

| Attribute | Meaning |
|---|---|
| `method`, `convention`, `variance_ddof`, `n` | Actual estimator, convention, variance divisor adjustment and sample size |
| `kind`, `support` | Selected `PearsonType` and final physical endpoints |
| `bounds`, `adopt_bounds` | Requested pair or `None`, and whether the endpoints were adopted |
| `n_below`, `n_above`, `n_outside` | Strict counts below and above support, and their sum. Endpoints count as inside. |
| `sample_moments`, `fitted_moments`, `residuals` | `FitMoments` tuples of mean, variance, skewness and kurtosis. Residuals equal fitted minus sample values. |
| `classification_tolerance`, `boundary_margins` | Comparison tolerance and signed differences from the classifier's reference values |

For skewness `s` and Pearson kurtosis `k`, the margins always include
`domain = k - (1 + s**2)` and `symmetry = s`. The symmetric branch
adds `normal = k - 3` and `uniform = k - 1.8`. The asymmetric branch
adds `gamma = 2*k - 3*s**2 - 6`. Near the gamma line the exponential
checks are `exponential_skew_squared = s**2 - 4` and
`exponential_kurtosis = k - 9`. Elsewhere the inverse gamma check is
`inverse_gamma = kappa - 1`, where
`kappa = s**2 * (k+3)**2 / (4 * (4*k - 3*s**2) * gamma)`.
Each margin uses its own scale. Zero identifies the corresponding
reference value. Sampling variability can exceed the numerical tolerance
by many orders of magnitude. See the [bootstrap example](TUTORIALS.md#bootstrap-family-selection).

### Maximum likelihood and L-moments

Pass `method="MLE"` or `method="LMOM"` and an explicit `family`. The
[admissible models](ESTIMATION.md#admissible-models) are NORMAL, I, II,
III, V, VIII, IX, X and XII. A missing or unsupported family raises
`UnsupportedTypeError`. Supply finite fixed bounds for bounded laws,
`(origin, np.inf)` for III and V, and optionally for X. For X, omitting
bounds estimates the location too. Omit bounds for NORMAL. The sample
must contain at least two distinct values. The diagnostics object is
`FamilyFitDiagnostics`. It exposes fitted parameters and solver details,
log likelihood for MLE and sample and fitted L-moments for LMOM.

## Distribution object methods

`get_dist`, `from_moments` and `fit` return a `FrozenPearson`. This
runtime-checkable typing protocol describes the common methods below,
the `kind` property (a `PearsonType`) and a writable `random_state`.
It includes laws with reflected support. SciPy generators such as
`TypeIII` return objects with this interface when called with parameters.

| Method | Meaning |
|---|---|
| `pdf(x)`, `logpdf(x)` | Density and log density |
| `cdf(x)`, `logcdf(x)` | Lower-tail probability and logarithm |
| `sf(x)`, `logsf(x)` | Upper-tail probability and logarithm |
| `ppf(q)`, `isf(q)` | Inverse lower and upper tail |
| `stats(moments="mvsk")` | Mean, variance, skewness, **excess** kurtosis |
| `moment(n, *, strict=False)` | Raw noncentral moment E[X**n] |
| `moment_exists(n, *, strict=False)` | Whether the absolute moment of order n exists |
| `moment_existence_limit(*, strict=False)` | Exclusive order cutoff, or infinity if all orders exist |
| `mean()`, `var()`, `std()` | Distribution moments |
| `median()`, `interval(confidence)` | Median and equal-tail interval for confidence in [0, 1] |
| `support()` | Lower and upper support bounds |
| `entropy()` | Differential entropy in nats |
| `rvs(size=None, random_state=None)` | Samples with the requested size or the broadcast parameter shape |

Probability functions accept scalar or NumPy array inputs. `ppf`/`isf` use
exact endpoints and return NaN outside [0,1]. Moment values can be NaN or
infinite where the relevant moments do not exist. Use `kind.name`
to identify a family; `dist_name`, public `skew()`, and public `kurt()` are not
promised methods. `stats(moments="k") + 3` converts to Pearson kurtosis.

## Explicit family parameters

Calling `get_dist(kind)` freezes the family defaults. Parameter arrays must
broadcast together and satisfy the declared domain at every element. The
direct bounded generator methods for density, probability and inversion
return NaN at invalid shape entries. Freezing or sampling rejects the
invalid array.

In `get_dist`, `scale` is an alias for `a` in II/VIII/IX, `theta` in III/VI/X,
`beta` in V, `b` in XI and `sigma` in XII. In XII, `loc` is an alias for
`lambda_`. Supplying both names for one parameter raises `ValueError`, even
when the values agree. Both `a` and `b` in Type I are shapes. Direct
SciPy generators retain their own signatures. In particular, the outer
`scale` in `TypeII(m, a, scale=s)` and `TypeX(theta, scale=s)` multiplies
the inner width by `s`.

| Type | `get_dist` parameters | Representation |
|---|---|---|
| `NORMAL` | `loc`, `scale>0` | Normal |
| `I` | `a>0`, `b>0`, `loc`, `scale>0` | Beta on [loc, loc+scale] |
| `II` | `m>0`, `a>0`, optional `loc` | Symmetric beta with shape m+1 and half-width a |
| `III` | `k>0`, `theta>0`, `loc` | Gamma |
| `IV` | `m>0.5`, `nu`, `loc`, `scale>0` | Pearson IV; direct specs also accept legacy alpha/lambda_ aliases |
| `V` | `m>0`, `beta>0`, `loc` | Inverse gamma |
| `VI` | `m>0`, `n>0`, `theta>0`, `loc` | Beta prime |
| `VII` | `nu>0`, `loc`, `scale>0` | Student t with nu degrees of freedom |
| `VIII` | `0<m<=1`, `a>0`, optional `loc` | Symmetric U-shaped beta; uniform at m=1 |
| `IX` | `0<m<1`, `a>0`, `loc` | Beta(1,m) on [loc-a,loc] |
| `X` | `theta>0`, `loc` | Exponential |
| `XI` | `m>1`, `b>0`, `loc` | Lomax (shifted Pareto II) |
| `XII` | `m>0`, `n>0`, `lambda_`, `sigma>0` | Bounded beta on [lambda_-sigma,lambda_+sigma] |

```python
import numpy as np
from pearson_py import PearsonType, get_dist

dist = get_dist(PearsonType.VI, m=3.0, n=6.0, theta=2.0, loc=-1.0)
np.testing.assert_allclose(dist.mean(), 0.2)
np.testing.assert_allclose(dist.support(), [-1.0, np.inf])
```

## Endpoint-relative quantiles

Frozen Types I, II, VIII, IX and XII support four additional methods.
Use `isinstance(law, BoundedPearson)` to check for this interface.

| Method | Result |
|---|---|
| `ppf_extended(q)` | Lower-tail quantile as an `EndpointQuantile` |
| `isf_extended(q)` | Upper-tail quantile as an `EndpointQuantile` |
| `cdf_extended(x)` | CDF evaluated from an `EndpointQuantile` |
| `sf_extended(x)` | Survival probability evaluated from an `EndpointQuantile` |

A small shift can disappear when added to a support endpoint. In this
example the distribution on [1, 2] has CDF `(x - 1)**0.1`. Its first
percentile lies only `1e-20` above 1.

```python
import math
from pearson_py import BoundedPearson, PearsonType, get_dist

law = get_dist(PearsonType.I, a=0.1, b=1, loc=1, scale=1)
assert isinstance(law, BoundedPearson)
x = law.ppf_extended(0.01)
assert x.value == x.endpoint == 1.0
assert x.side == "lower"
assert math.isclose(x.distance, 1e-20)
assert law.cdf(x.value) == 0
assert math.isclose(law.cdf_extended(x), 0.01)
assert math.isclose(law.sf_extended(x), 0.99)
```

Keep the whole result for probability calculations. Its `value` field is the
ordinary float64 projection. Use `endpoint + distance` on the lower side and
`endpoint - distance` on the upper side as exact identities. Evaluating
these sums in float64 can discard the offset. The side refers to the closer
support endpoint, which can differ from the requested tail for skewed laws.

The distance is in physical units. Its natural logarithm, `log_distance`,
can remain finite even if `distance` rounds to zero. At an exact endpoint the
distance is zero and its logarithm is negative infinity. Probabilities outside
[0, 1] or NaN produce NaN numeric fields and side `"invalid"`. Array inputs
broadcast with the frozen parameters and yield one result with an array per
field. Forward evaluation checks that the supplied anchor matches the
corresponding endpoint of the receiving law and uses that law's beta shapes.

The extended inverse checks the retained coordinate using the smaller tail.
An unresolved probability raises `PrecisionError`. A loss in the float projection
alone does not issue a warning here. Ordinary `ppf` and `isf` keep their
[precision warnings](#exceptions-and-validation). All operations use float64.

## Raw moments and sampling

For a nonnegative integer order, `moment(n)` evaluates the integral of
`x**n` against the law. Order zero returns one. The following limits
apply to positive orders, including equality at a divergence boundary.

| Family | Finite when |
|---|---|
| IV | `n < 2*m - 1` |
| V and XI | `n < m` |
| VI | `n` is strictly below the second shape parameter |
| VII | `n < nu` |
| Remaining families | All finite orders |

Divergent even moments return positive infinity. For divergent odd moments,
two-sided laws return NaN, right-tailed one-sided laws return positive
infinity, and reflected left-tailed laws return negative infinity. A finite
moment may also exceed the float64 range. Use `moment_exists(n)` to distinguish
overflow from divergence. Both queries broadcast over frozen parameter arrays.

```python
from pearson_py import from_moments

law = from_moments(0, 1, 0, 6)
assert law.moment_existence_limit() == 6
assert law.moment_exists(5)
assert not law.moment_exists(6)
assert law.moment(6) == float("inf")
```

For a heavy-tailed law built from moments, the library checks the input
skewness and Pearson kurtosis before rounding the fitted shapes. Type V uses
only skewness and Type VII uses only kurtosis. Exact equality rules out a
finite moment. If the inputs fall to one side but moving each by at most one
adjacent float can reach the integer cutoff, the library reports the affected
moment as nonfinite and emits `PearsonPrecisionWarning`. Pass `strict=True` to any of
the three methods to raise `PrecisionError` on ambiguity. Orders clearly
below or above the interval remain usable in strict mode. For explicit
shapes, even one floating-point step across the cutoff counts. Use
`moment_exists(n)` for the decision because the displayed limit is rounded.

Types I, II, VIII, IX and XII use the density limit from inside the support
at each endpoint. For the beta shape associated with that endpoint, the
limit is infinite below one, zero above one, and the opposite shape divided
by the support width at one. These families invert uniforms directly on
the physical support. Reproducing an experiment requires recording the
package and dependency versions, the random generator and the seed.
Bounded moment fits can give different draws from earlier versions.

Assign an integer seed or NumPy `Generator` or `RandomState` to
`law.random_state` to use one stream across calls. Passing a separate
`random_state` to `rvs` overrides it for that call. Pickling and restoring
a law preserves the assigned stream position. For comparisons across
constructors, use a fresh NumPy `Generator` with the same seed for each
law and record the constructor. Different sampling algorithms may use
different numbers of random draws.

## Exceptions and validation

Import the following exceptions and warnings from `pearson_py` or
`pearson_py.exceptions`. All four named exceptions derive from `PearsonError`.

| Category | When it applies |
|---|---|
| `MomentDomainError` (also `ValueError`) | Infeasible moments or inconsistent support bounds |
| `UnsupportedTypeError` | Unavailable distribution or fitting method |
| `PrecisionError` (also `ValueError`) | Bounded support that collapses or overflows, unresolved Type IV coordinates or extended beta quantiles, or an ambiguous moment cutoff in strict mode |
| `ConvergenceError` (also `RuntimeError`) | Failed normalization, quadrature or numerical inversion |
| `PearsonPrecisionWarning` (a `RuntimeWarning`) | A value was returned with limited precision, including an ambiguous moment cutoff or a Type IV interior quantile that overflowed to signed infinity |

`get_dist` raises `TypeError` for unknown parameter names and `ValueError`
for invalid parameter values or duplicate aliases.

`BetaQuantilePrecisionWarning`, a subclass of `PearsonPrecisionWarning`, identifies float64 support-resolution limits.
The public bounded inverses report the requested probability, achieved
absolute error and probability bracket at adjacent support values. The warning
criterion is an error above `min(1e-10, 1e-6 * min(q, 1-q))`.
See [the numerical validation policy](NUMERICAL_VALIDATION.md)
for precision warnings, reference formulas, and accuracy targets.
