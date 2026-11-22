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
| `from_moments` | `(mean, var, skew, kurt, /, bounds=None)` | Construct from Pearson moments |
| `fit` | `(data, /, method="MM", *, bounds=None)` | Ordinary method-of-moments fit |
| `get_dist` | `(ptype, /, **params)` | Construct an explicit Pearson family |

The first four `from_moments` arguments are positional-only; `classify_type`
also accepts moments by keyword. Normal input kurtosis is
3, not 0. Inputs must be finite, variance positive, and moments in the supported
Pearson domain with `kurt > 1 + skew**2`. The classifier reaches 0/I/II/III/IV/V/VI/VII/VIII/X; use
`get_dist` for IX/XI/XII. `bounds` is a consistency check on the
support, not a constraint or truncation: four moments already determine the
support, so construction raises `MomentDomainError` when the implied support
differs from `bounds` by more than `1e-4` standard deviations (Type I adopts
endpoints supplied within that tolerance). Malformed bounds raise `ValueError`.

`fit` rejects nonfinite observations and fewer than two observations. Constant
samples, samples with only two distinct values, and other infeasible moment combinations raise a domain error. `method="MLE"`
is unavailable and raises `UnsupportedTypeError`. `method="LMOM"` currently
uses the MM fallback; it does not compute L-moments.

## Distribution object methods

The public interface is the SciPy **frozen-style** surface across supported
SciPy versions; it does not switch to the new `ContinuousDistribution` surface.

| Method | Meaning |
|---|---|
| `pdf(x)`, `logpdf(x)` | Density and log density |
| `cdf(x)`, `logcdf(x)` | Lower-tail probability and logarithm |
| `sf(x)`, `logsf(x)` | Upper-tail probability and logarithm |
| `ppf(q)`, `isf(q)` | Inverse lower and upper tail |
| `stats(moments="mvsk")` | Mean, variance, skewness, **excess** kurtosis |
| `moment(n)` | Raw noncentral moment E[X**n] |
| `mean()`, `var()`, `std()` | Distribution moments |
| `support()` | Lower and upper support bounds |
| `entropy()` | Differential entropy in nats |
| `rvs(size=None, random_state=None)` | Samples; `None` gives scalar, tuple gives matching shape |

Probability functions accept scalar or NumPy array inputs. `ppf`/`isf` use
exact endpoints and return NaN outside [0,1]. Moment values can be NaN or
infinite where the relevant moments do not exist. Use `kind.name`
to identify a family; `dist_name`, public `skew()`, and public `kurt()` are not
promised methods. `stats(moments="k") + 3` converts to Pearson kurtosis.

## Explicit family parameters

Calling `get_dist(kind)` freezes the family defaults. Array-valued parameters must satisfy the same domain at every element. The table lists `get_dist` keyword names and ordinary parameter domains.
Generic SciPy location/scale arguments may also shift the normalized generator
where applicable. Prefer the family names shown below; do not pass both a
family scale and a competing generic scale.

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

## Exceptions and validation

`MomentDomainError` denotes invalid moment inputs and is also a `ValueError`;
`UnsupportedTypeError` denotes unavailable fitting/type operations. `get_dist`
rejects invalid parameter values, including a non-positive `scale`, with
`ValueError` and unknown parameter names with `TypeError`; numerical routines
may raise on unresolved calculations. Frozen distributions can be pickled and
copied.
All derive or behave as documented by the relevant entry point; import
package exceptions from `pearson_py.exceptions` or the package root.

Type IV additionally rejects shapes when `2*m-1` overflows or its scaled
coordinate width is below float64 resolution at the coordinate center.
Unreliable quadrature raises `RuntimeError`. A finite theoretical quantile
outside the representable physical range returns an infinity with
`RuntimeWarning`; it is not evidence of an infinite-support endpoint request.

`BetaQuantilePrecisionWarning` identifies float64 support-resolution limits.
See [the numerical validation policy](NUMERICAL_VALIDATION.md)
for precision warnings, reference formulas, and accuracy targets.
