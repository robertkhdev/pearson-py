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
controls tail orientation; supported one-sided negative-skew moment constructions
are reflected around the requested mean.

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

The taxonomy includes overlapping beta parameterizations and historical extension
names. Distribution support and density behavior are the contract; see
[the API parameter table](API_REFERENCE.md#explicit-family-parameters).

## Fit observed data

Use `fit(data, method="MM")` for ordinary method of moments. Empirical moments
are uncertain and family classification can change near a boundary. Inspect the
fit against data and validate the probabilities used by your application.

```python
import numpy as np
from pearson_py import fit

rng = np.random.default_rng(42)
data = rng.gamma(shape=4.0, scale=1.5, size=1000)
dist = fit(data, method="MM")
print(dist.kind.name, dist.stats(moments="mvsk"))
assert np.isfinite(dist.ppf(0.95))
```

`LMOM` currently calls the MM fallback and provides no extra outlier resistance.
`MLE` is unavailable and raises `UnsupportedTypeError`. Neither is a recovery
strategy for invalid data. Remove nonfinite observations only when justified by
the data source; do not discard outliers merely to force a fit.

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

Type IV CDF/quantile evaluation uses numerical integration and checked inversion;
batches and sampling inherit that cost. Shapes with overflowing coordinate power
or unresolved coordinate width are rejected. Unreliable quadrature raises, and
quantiles outside the physical float64 range emit a warning and return infinity. Finite beta support may have no
representable float matching an extreme requested probability. Precision
warnings identify that condition rather than promise an exact round trip.

See [numerical policy](NUMERICAL_VALIDATION.md) and
[reproducible tutorials](TUTORIALS.md). A green package suite is evidence for its
stated cases, not a universal accuracy guarantee.
