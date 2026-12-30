# Upgrading to 0.2.0rc1

## From 0.2.0b2

Public call signatures are unchanged. Recheck results that depend on
extreme quantiles, log probabilities, or densities at very small scales.
For example, the Type V log CDF at 0.001 with unit shape and scale
now returns −1,000. The ordinary CDF rounds to zero. The Type VII
inverse survival function with one degree of freedom at probability
1e−120 returns about 3.1831e119 across the tested SciPy versions.

The corrected inverse functions can also change the last digits of
seeded Type VI and VII draws. For an exact replay, keep the original
software build, NumPy and SciPy versions, random generator and seed.
Recheck stored simulations that use exact equality or a cutoff close
to a simulated value.

Record the [build identifier](README.md#citing-the-software) and check
your parameter range against the [numerical guidance](docs/NUMERICAL_VALIDATION.md).

## From 0.2.0b1

The remaining sections cover changes introduced in 0.2.0b2 that also
apply to this candidate.

## Location and scale

Use one name per location and scale in `get_dist`. Previously, supplying
both `theta` and `scale` could replace the scale in a gamma law or multiply
it in an exponential law. These calls now raise `ValueError`, even if the
values agree. Choose the intended physical scale. The
[parameter table](docs/API_REFERENCE.md#explicit-family-parameters)
lists all aliases.

```python
import numpy as np
from pearson_py import FrozenPearson, PearsonType, TypeX, get_dist

gamma: FrozenPearson = get_dist(PearsonType.III, k=2, theta=3)
assert isinstance(gamma, FrozenPearson)
assert gamma.mean() == get_dist(PearsonType.III, k=2, scale=3).mean() == 6

# An intentional outer scale on a SciPy generator can be combined explicitly.
exponential = get_dist(PearsonType.X, theta=3 * 4)
assert exponential.mean() == TypeX(3, scale=4).mean() == 12
gamma.random_state = np.random.default_rng(2026)
draws = gamma.rvs(4)
gamma.random_state = np.random.default_rng(2026)
np.testing.assert_array_equal(draws, gamma.rvs(4))
```

Pass a finite positive real `tol` to `classify_type`. For symmetric moments,
`from_moments` uses the uniform limit when Pearson kurtosis is within
`1e-8` of 1.8. Values between `1e-8` and `1e-6` below 1.8 now retain
their U-shaped density. Explicit Type VIII parameters require `0 < m <= 1`.

Catch `PrecisionError` before `ValueError` to record requests beyond
float64 resolution separately. Catch `ConvergenceError` for failed numerical
solves. To flag limited accuracy in results that were returned, filter
`PearsonPrecisionWarning`. All three names are exported by `pearson_py`.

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

When updating a script that manually negated gamma draws, pass the signed
skewness directly and remove the extra reflection. With a nonzero mean,
reflecting about zero would move the mean. The example below checks the
support, a lower-tail probability and a quantile.

```python
import numpy as np
from pearson_py import from_moments

right = from_moments(5, 1, 1, 4.5)
left = from_moments(5, 1, -1, 4.5)
np.testing.assert_allclose(left.support(), [-np.inf, 7])
np.testing.assert_allclose(left.cdf(3), right.sf(7))
np.testing.assert_allclose(left.ppf(0.01), 10 - right.isf(0.01))
```

## Fitting and numerical behavior

Earlier `LMOM` calls computed ordinary sample moments. For that estimator
select `method="MM", convention="sample"`. The new `LMOM` method uses
unbiased sample L-moments. Both `LMOM` and `MLE` now require an explicit
[model family and applicable fixed support](docs/ESTIMATION.md#admissible-models).
An omitted or unsupported family raises `UnsupportedTypeError`. For MM, select
`convention="empirical"` to use divisor n for the variance. Existing
`fit(data)` calls still return a frozen law. Use `fit_with_diagnostics`
when the analysis needs both the law and a fit record.

For a script that previously called `fit(data, method="LMOM")`, the
sample convention preserves the estimator that those calls actually used.
Changing the divisor changes the physical scale even when the standardized
shape stays the same.

```python
import numpy as np
from pearson_py import fit, fit_with_diagnostics

data = [1.0, 2.0, 3.0]
sample = fit(data, method="MM", convention="sample")
empirical, info = fit_with_diagnostics(data, convention="empirical")
assert empirical.kind is sample.kind
np.testing.assert_allclose([sample.var(), empirical.var()], [1, 2 / 3])
np.testing.assert_allclose(empirical.stats("sk"), sample.stats("sk"))
assert info.variance_ddof == 0 and info.n_outside == 0
```

The updated calculation centers and scales the data before forming
powers. Even with the same convention, rounding can change family
selection near a boundary. Use a finite real numeric array. Resolve
masked values explicitly and convert numeric strings before fitting.

For MM, `bounds` now verifies the implied support while preserving the original
moments. To reproduce earlier Type I endpoint adoption, pass
`adopt_bounds=True` along with a consistent pair. Inspect the implied
change to the moments before using a modified law.

```python
import numpy as np
from pearson_py import from_moments

target = (0.0, 1.0, 1.0, 3.0)
bounds = (-1 + 9e-5, 3 + 9e-5)
original = from_moments(*target)
verified = from_moments(*target, bounds=bounds)
adopted = from_moments(*target, bounds=bounds, adopt_bounds=True)
assert verified.support() == original.support()
np.testing.assert_allclose(adopted.mean() - original.mean(), 9e-5, atol=1e-15)
```

Type IV uses normalized quadrature and checked inversion, so timing assumptions based
on the earlier interpolation implementation must be remeasured. Endpoint and
numerical-domain warnings are meaningful evidence and should be investigated.
