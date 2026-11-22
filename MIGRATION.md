# API migration for the research beta

## Kurtosis

`from_moments(mean, variance, skewness, kurtosis)` and `classify_type` continue
to take **Pearson kurtosis beta2**. A normal input is `(0,1,0,3)`.

Public SciPy-style `stats(moments="k")` now returns **Fisher/excess kurtosis**,
beta2-3. Earlier versions returned Pearson kurtosis at that boundary and
corrupted SciPy's derived raw fourth moments. Internal spec `kurt()` retains
Pearson kurtosis.

```python
import numpy as np
from pearson_py import from_moments

dist = from_moments(0.0, 1.0, 0.0, 3.0)
mean, variance, skew, excess = dist.stats(moments="mvsk")
pearson = excess + 3.0
np.testing.assert_allclose([mean, variance, skew, pearson], [0, 1, 0, 3])
assert dist.moment(4) == 3.0
```

When a calculation needs Pearson kurtosis, add 3 to the value returned by
`stats("k")`. Continue to pass Pearson kurtosis to the constructor.

## Coefficient conversion

Use `pearson_py.param_conversion.pearson_coefficients_from_stddev` when the
second argument is a standard deviation. For a normal distribution with mean
7 and standard deviation 3, the log-density derivative is `(7 - x) / 9`.

```python
from pearson_py.param_conversion import pearson_coefficients_from_stddev

coeff = pearson_coefficients_from_stddev(7, 3, 0, 3)
assert coeff == {"a1": -1.0, "a0": 7.0, "b2": 0.0, "b1": 0.0, "b0": 9.0}
```

## Distribution protocol and construction

The same frozen-style surface (`ppf`, `stats`, `rvs`, etc.) is used across
supported SciPy versions. Automatic switching to `ContinuousDistribution` is
deferred. Use `kind.name` to identify the Pearson family across SciPy versions.

The four `from_moments` moment arguments are positional-only. Use public `stats(moments="s")`
and `stats(moments="k")` instead of assuming public `skew()`/`kurt()` methods.
Negative-skew moment constructions reflect applicable one-sided families;
Type XI's `b` is its physical scale. Corrected Type II and VII boundary behavior
may change results previously produced by arbitrary fallback values.

## Fitting and numerical behavior

MLE remains unavailable; LMOM remains the ordinary-MM fallback. Type IV now
uses normalized quadrature and checked inversion, so timing assumptions based
on the earlier interpolation implementation must be remeasured. Endpoint and
numerical-domain warnings are meaningful evidence and should be investigated.
