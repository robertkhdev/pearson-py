# User guide

## Quick start

`pearson_py` constructs continuous distributions from four moments or explicit
family parameters. Install from source using the [installation guide](INSTALLATION.md).

```python
import numpy as np
from pearson_py import from_moments

dist = from_moments(10.0, 4.0, 0.5, 4.0)
print(dist.mean(), dist.var(), dist.kind.name)
probabilities = np.array([0.05, 0.5, 0.95])
quantiles = dist.ppf(probabilities)
np.testing.assert_allclose(dist.cdf(quantiles), probabilities, atol=1e-9)
print(dist.rvs(size=(2, 3), random_state=42))
```

## Moments and conventions

The four moment inputs are mean, variance, skewness, and **Pearson kurtosis
beta2**. They are positional-only in `from_moments`; `classify_type` also accepts
those inputs by keyword. Beta2 is the fourth
central moment divided by variance squared; a normal distribution has beta2=3.
Public SciPy-style `stats(moments="k")` returns **excess kurtosis**, beta2-3.
Internal spec `kurt()` methods retain Pearson kurtosis. Convert exactly once
when comparing public statistics with Pearson-kurtosis inputs.

```python
import numpy as np
from pearson_py import from_moments

normal = from_moments(0.0, 1.0, 0.0, 3.0)
mean, variance, skewness, excess_kurtosis = normal.stats(moments="mvsk")
np.testing.assert_allclose([mean, variance, skewness, excess_kurtosis], [0, 1, 0, 0])
assert normal.moment(4) == 3.0  # raw fourth moment
assert excess_kurtosis + 3.0 == 3.0  # Pearson kurtosis
```

`moment(n)` means the raw moment E[X**n], not a standardized or central moment.
Variance is not the second raw moment unless the mean is zero. Skewness sign
controls tail orientation. For a one-sided law with negative skewness the
library negates a right-tailed law constructed with the opposite mean.

## Pearson distribution types

Moment classification reaches Types 0/I/II/III/IV/V/VI/VII/VIII/X. Boundary or
alternative parameterizations IX/XI/XII are available explicitly. Parameter
names for `get_dist` differ from names on SciPy's standard families; consult
[the parameter table](API_REFERENCE.md#explicit-family-parameters).

```python
import numpy as np
from pearson_py import PearsonType, get_dist

beta = get_dist(PearsonType.I, a=2.0, b=5.0, loc=-1.0, scale=3.0)
np.testing.assert_allclose(beta.support(), [-1, 2])
lomax = get_dist(PearsonType.XI, m=5.0, b=7.0, loc=3.0)
assert np.isclose(lomax.mean(), 4.75)
```

The [family definitions](RESEARCH_METHODS.md#family-definitions) show
which labels represent overlapping laws. For example, an explicit Type IX
can return as Type I when reconstructed from four moments.

## Fit observed data

A distribution can match all four targets while assigning zero probability
to a region containing some observations. Before using the fit for prediction
or likelihood calculations, compare the sample with the returned support.

```python
import numpy as np
from pearson_py import fit_with_diagnostics

data = np.random.default_rng(42).uniform(size=100)
law, report = fit_with_diagnostics(data)
print(report.kind.name, report.support)
print("below and above support", report.n_below, report.n_above)
print("fitted minus sample", report.residuals)
lo, hi = report.support
outside = (data < lo) | (data > hi)
assert report.n_outside == np.count_nonzero(outside) == 4
assert np.all(law.pdf(data[outside]) == 0)
```

The fitted Type I upper endpoint is about 0.956. Four observations exceed
it even though the moment residuals are close to zero. The fit uses all
100 values. Investigate whether the family and estimation method suit the
application before using this law. A `bounds` check verifies endpoints
without expanding support to cover the sample.

The default `convention="sample"` uses variance divisor n−1. Use
`convention="empirical"` for divisor n. Both use ordinary empirical shape
ratios and report Pearson kurtosis. The law's `stats("k")` returns excess
kurtosis. See the [fit record](API_REFERENCE.md#fit-diagnostics) and
[bootstrap example](TUTORIALS.md#bootstrap-family-selection).
For a specified family use [MLE or LMOM](ESTIMATION.md). In those fits
`bounds` fixes the support and `info.parameters` records the estimates.
Use the estimator-specific support rules before interpreting a fitted law.

## Numerical accuracy and performance

Prefer `sf` and `isf` for upper-tail calculations. Computing `1-cdf(x)` or
`ppf(1-q)` can destroy small tail probabilities. Use `logpdf`, `logcdf`, and
`logsf` when supported logarithmic behavior is needed.

```python
import numpy as np
from pearson_py import PearsonType, get_dist

normal = get_dist(PearsonType.NORMAL, loc=0.0, scale=1.0)
assert np.isfinite(normal.logpdf(100.0))
assert normal.sf(10.0) > 0.0
x = normal.isf(1e-20)
np.testing.assert_allclose(normal.sf(x), 1e-20, rtol=1e-12)
```

For repeated evaluations at fixed parameters, pass a NumPy array to the
frozen law. This allows one call to the underlying array implementation
where available. Varying shapes can require per-element evaluation.
Bounded beta laws retain individual checks for difficult tails and inverse
results that fail the probability tolerance.

Type IV CDF/quantile evaluation uses numerical integration and checked inversion.
Batches and sampling inherit that cost. Shapes with overflowing coordinate power
or unresolved coordinate width are rejected. Unreliable quadrature raises, and
quantiles outside the physical float64 range emit a warning and return infinity. Finite beta support may have no
representable float matching an extreme requested probability. Precision
warnings identify that condition rather than promise an exact round trip.

See [numerical policy](NUMERICAL_VALIDATION.md) and
[reproducible tutorials](TUTORIALS.md). A green package suite is evidence for its
stated cases, not a universal accuracy guarantee.
