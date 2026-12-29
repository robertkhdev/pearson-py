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
optional plotting. See the [estimator guide](ESTIMATION.md) for an example
comparing MLE and LMOM on the same bounded observations.

## Bootstrap family selection

A family label can change when the sample changes. This example treats
the 100 synthetic observations as independent and resamples them with
replacement. It records every attempted fit, including failures.

```python
from collections import Counter

import numpy as np
from pearson_py import PearsonError, fit

data = np.random.default_rng(42).gamma(4, 1.5, size=100)
original = fit(data).kind.name
rng = np.random.default_rng(235)
families, failures = Counter(), Counter()
replicates = 200
for _ in range(replicates):
    draw = rng.choice(data, size=data.size, replace=True)
    try:
        law = fit(draw)
    except PearsonError as error:
        failures[type(error).__name__] += 1
    else:
        families[law.kind.name] += 1

successful = sum(families.values())
assert successful + sum(failures.values()) == replicates
changed = successful - families[original]
print("original family", original)
print("family counts", families, "failed fits", failures)
print("changed family", changed, "of", successful, "successful fits")
```

The original fit selected Type I. In the local example 32 of 200 resamples
changed family and all fits succeeded. This fraction describes sensitivity
to resampling these observations. It gives no probability that a family is
the true generating model. Dependent observations need a resampling scheme
that preserves their dependence.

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

From a source checkout with the library installed, run

```sh
python docs/examples/benchmark_runner.py --size 4096 --iv-size 32 \
    --repeats 5 --scalar-loops 20 --output timings.json
```

Add `--case III --case III_reflected` to focus on gamma and reflected gamma.
The full run covers 13 families plus the reflection. It times construction
separately from calls on a frozen distribution. Each available constructor
gets the same scalar and array inputs for `pdf`, `logpdf`, `cdf`, `sf`,
`logcdf`, `logsf`, `ppf` and `isf`. Type IV uses at most 32 points here
because its numerical integration and inversion are expensive.

The JSON includes per-call times in nanoseconds for every repeat, their
median and the largest observed absolute error. One checked warm-up precedes
each measurement. Each repeat times one construction, one array call or the
specified number of scalar calls. Checks run outside the timer on the warm-up
and the last result of each repeat. A failure is recorded and gives the
command a nonzero exit status.

For a comparison, run the same script in each environment. Verify the driver
hash, dependencies, settings and grid hashes. Match rows by case, constructor,
operation, mode and size. Divide the earlier median by the later median to
compare elapsed time. Keep failed rows visible and exclude them from ratios.
Use the runtime hashes to identify the actual code imported in each run.
These measurements describe warm calls on the chosen machine and inputs.
See the [accuracy checks](NUMERICAL_VALIDATION.md#benchmark-checks).
