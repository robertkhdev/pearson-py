# Tutorials

These small synthetic examples demonstrate the API. They do not establish an
application-specific fit or statistical guarantee.

## Getting started

```python
import numpy as np
from pearson_py import from_moments

dist = from_moments(2.0, 1.0, 1.0, 4.5)
q = np.array([0.01, 0.1, 0.5, 0.9, 0.99])
np.testing.assert_allclose(dist.cdf(dist.ppf(q)), q, atol=1e-10)
np.testing.assert_allclose(dist.stats(moments="mvsk"), [2, 1, 1, 1.5])
print(dist.ppf(q))
```

## Fit and inspect synthetic data

```python
import numpy as np
from pearson_py import fit

rng = np.random.default_rng(2026)
data = rng.gamma(shape=4.0, scale=0.5, size=1000)
dist = fit(data, method="MM")
print(dist.kind.name)
print("mean and variance", dist.stats(moments="mv"))
print("selected quantiles", dist.ppf([0.05, 0.5, 0.95]))
assert np.all(np.isfinite(dist.ppf([0.05, 0.5, 0.95])))
```

Inspect a Q-Q plot or empirical CDF and assess the probabilities that matter for
the application. Matching sample moments alone does not establish tail fit.
The notebook [quickstart_guide.ipynb](examples/quickstart_guide.ipynb) includes
optional plotting. Method-of-moments uncertainty and classification sensitivity
should be assessed using a study suited to the data; no alternative estimator
is implemented by selecting `LMOM` or `MLE`.

## Explicit parameters and an independent reference

```python
import numpy as np
from scipy.stats import lomax
from pearson_py import PearsonType, get_dist

dist = get_dist(PearsonType.XI, m=5.0, b=7.0, loc=3.0)
reference = lomax(5.0, loc=3.0, scale=7.0)
x = np.array([3.0, 5.0, 10.0])
np.testing.assert_allclose(dist.cdf(x), reference.cdf(x))
np.testing.assert_allclose(dist.mean(), 4.75)
```

## Reflection and tail calculations

```python
import numpy as np
from pearson_py import from_moments

left = from_moments(0.0, 1.0, -1.0, 4.5)
right = from_moments(0.0, 1.0, 1.0, 4.5)
x = np.array([-2.0, -1.0, 0.0, 1.0])
np.testing.assert_allclose(left.cdf(x), right.sf(-x))
np.testing.assert_allclose(left.stats(moments="s"), -1.0)
```

Use `sf`/`isf` for small upper tails instead of subtracting probabilities from
one. Use independent references for numerical accuracy; a CDF/PPF round trip
alone can pass when both methods share the same error.

## Benchmarks

Run `python docs/examples/benchmark_runner.py --size 1000` from an installed
source checkout, or the Type IV benchmark for its reference comparison. Timings
include environment metadata, and failed calculations are reported as failures
instead of being dropped from the sample.

Benchmark output is computed from independently authored Python inputs and
references. Run the script in your environment to measure timing and accuracy.
