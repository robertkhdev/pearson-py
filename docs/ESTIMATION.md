# Choosing and checking an estimator

Use `method="MM"` without a family to select a Pearson law from four
moments. Use `method="MLE"` or `method="LMOM"` when the model family
is specified before fitting. Maximum likelihood uses the observed
log densities. The L-moment method matches expectations derived from
ordered samples. Neither method selects a family for you.

Suppose the observations are fractions with known physical limits 0 and 1.
Fit both estimators on exactly that support.

```python
import numpy as np
from pearson_py import PearsonType, fit_with_diagnostics

x = [0.15, 0.23, 0.25, 0.42, 0.67, 0.72]
options = dict(family=PearsonType.I, bounds=(0.0, 1.0))
likelihood, mle = fit_with_diagnostics(x, "MLE", **options)
moments, lm = fit_with_diagnostics(x, "LMOM", **options)
assert mle.n_outside == lm.n_outside == 0
np.testing.assert_allclose(mle.log_likelihood, sum(likelihood.logpdf(x)))
np.testing.assert_allclose(lm.sample_l_moments, lm.fitted_l_moments)
print(mle.parameters, lm.parameters)
print(likelihood.sf(0.8), moments.sf(0.8))
```

The estimated beta shapes are approximately (1.976, 2.843) under MLE
and (1.135, 1.655) under LMOM. Even with identical limits, six observations
leave considerable uncertainty about the upper tail.

## Admissible models

Use `family=PearsonType.…` and pass the indicated `bounds` to `fit` or
`fit_with_diagnostics`. All methods require a finite one-dimensional real
sample. MLE and LMOM require at least two distinct values. The default
four-moment method requires three. With MLE and LMOM leave `convention` and
`adopt_bounds` at their defaults. The variance divisor applies only to MM.

| Family | Bounds | Estimated parameters | Matched L-moment orders |
|---|---|---|---|
| NORMAL | Omit | Location and standard deviation | 1, 2 |
| I | Finite fixed pair | Both beta shapes | 1, 2 |
| II | Finite fixed pair | Symmetric beta shape minus one, positive | 2 |
| III | `(origin, np.inf)` | Gamma shape and scale | 1, 2 |
| V | `(origin, np.inf)` | Inverse gamma shape and scale | 1, 2 |
| VIII | Finite fixed pair | Symmetric beta shape in (0, 1] | 2 |
| IX | Finite fixed pair | Upper endpoint shape in (0, 1) | 1 |
| X | `(origin, np.inf)` | Exponential scale | 1 |
| X | Omit | Exponential location and scale | 1, 2 |
| XII | Finite fixed pair | Both beta shapes | 1, 2 |

IV, VI, VII and XI have no validated family estimator here. They and a
missing family raise `UnsupportedTypeError` before sample processing.
They remain available through [explicit construction](API_REFERENCE.md#explicit-family-parameters).

For bounded families supply known limits, with every observation strictly
inside. The returned law must reproduce both endpoints exactly in float64.
Some decimal limits cannot be recovered from a center and a half-width.
An endpoint observation can correspond to a zero or infinite density.
If the instrument rounds or censors observations, model that process before
interpreting a continuous likelihood. For gamma and inverse gamma require
positive distances above the origin. A fixed exponential origin can equal
the sample minimum.

## Estimating equations

Write $l_1=\bar x$ and let $x_{(i)}$ denote observation $i$ in sorted
order, starting at one. The second unbiased sample L-moment is half the
average distance over distinct pairs. The implementation evaluates it in
$O(n\log n)$ time via adjacent gaps,

$$
l_2=\frac{1}{n(n-1)}\sum_{i=1}^{n-1}i(n-i)(x_{(i+1)}-x_{(i)}).
$$

The population quantities are $\lambda_1=E[X]$ and
$\lambda_2=\int F(x)(1-F(x))\,dx$. See the
[EnvStats documentation on unbiased L-moments](https://search.r-project.org/CRAN/refmans/EnvStats/html/lMoment.html).
Unbiased sample L-moments do not imply unbiased parameter estimates.

**Normal and exponential.** For a normal law both methods use the sample
mean. MLE uses the square root of the mean squared deviation with divisor
$n$. LMOM uses $\sqrt{\pi}\,l_2$. With a fixed exponential origin $a$,
both approaches estimate scale as $l_1-a$. With a free origin MLE uses
$\min x_i$ and $l_1-\min x_i$. LMOM uses $l_1-2l_2$ and $2l_2$.

**Gamma and inverse gamma.** Subtract the fixed origin to obtain $z_i$.
For gamma MLE solve
$\log k-\psi(k)=\log\bar z-\overline{\log z}$ and set
$\theta=\bar z/k$, where $\psi$ is the digamma function. See the
[NIST gamma estimation equations](https://www.itl.nist.gov/div898/handbook/eda/section3/eda366b.htm).
For inverse gamma apply the same equations to $1/z_i$, then invert the
scale. The reciprocal transformation has a parameter-independent Jacobian.

For LMOM solve $l_2/\bar z=1/[uB(1/2,u)]$, where $B$ is the beta
function. For III use $k=u$, $\theta=\bar z/u$. For V use $m=u+1$,
$\beta=u\bar z$. This requires a finite first moment. An inverse gamma
MLE can be valid even if its fitted mean is infinite.

**Bounded families.** Transform the fixed interval to the unit interval
and denote the sample there by $y$. For I and XII solve the beta scores
$\psi(a)-\psi(a+b)=\overline{\log y}$ and
$\psi(b)-\psi(a+b)=\overline{\log(1-y)}$. The beta log likelihood is
concave in the two shapes. The least-squares solver finds a zero of the
scores in log shapes. Both the scores and a Newton correction are checked.

For LMOM the mean fixes $p=a/(a+b)$. Solve for $a+b$ by matching the
unit beta L-scale

$$
\lambda_2=\frac{2B(2a,2b)}{(a+b)B(a,b)^2}.
$$

This follows by integrating $yf(y)(2F(y)-1)$ by parts using
$(y(1-y)f(y))'=(a-(a+b)y)f(y)$. The code evaluates a beta-function
ratio using the gamma duplication identity. An unbiased sample L-scale
can exceed the maximum attainable at a given mean.

For II and VIII set $a=b$. MLE uses the average of the two log targets
in the single score equation. LMOM uses only $l_2$ because symmetry fixes
the population mean at the midpoint. The uniform L-scale is $1/6$ on
the unit interval. A likelihood maximum at the uniform boundary is
admissible for VIII. II excludes that boundary. For LMOM, the same
boundary belongs to VIII. Near equality the implementation compares the
sample rank sum and the physical interval width using the exact binary
inputs. An admissible estimate too close to resolve raises `PrecisionError`.
An infeasible equation raises `MomentDomainError`.
For IX set $a=1$. MLE gives $b=-1/\overline{\log(1-y)}$ and LMOM
gives $b=(1-\bar y)/\bar y$. Require $0<b<1$ in either case.

## Reading the result

`fit` returns the law. The second value from `fit_with_diagnostics` is
a `FamilyFitDiagnostics` record for these two methods.

| Field | Interpretation |
|---|---|
| `method`, `kind`, `n` | Actual estimator, specified type and sample size |
| `parameters` | A fresh dictionary for `get_dist(info.kind, **info.parameters)` |
| `bounds`, `support` | Supplied fixed endpoints or `None`, and final physical endpoints |
| `n_below`, `n_above`, `n_outside` | Strict exclusions and their total |
| `solver`, `function_evaluations` | Closed form or numerical solver and its reported evaluations, excluding separate checks |
| `equation_error` | Absolute scalar equation residual or largest absolute beta score. Closed forms use `None`. |
| `boundary` | Free exponential MLE at the minimum or the included uniform boundary for VIII |
| `converged` | True on a returned fit. Failed solves raise an exception. |
| `log_likelihood` | Sum of physical log densities at the MLE, otherwise `None` |
| `sample_l_moments`, `fitted_l_moments`, `matched_orders` | Physical L-location and L-scale pairs and the orders actually matched. MLE uses `None` for both pairs and an empty tuple of orders. |

Scalar solves use Brent's method on the log of the unknown positive
shape or concentration. The numerical search range is $10^{-8}$ to
$10^7$. The two-shape beta solve uses this range for each shape. A
search limit is a computational guard. A solution at a guard is rejected.
The residual limit is $10^{-9}$ in the solved equation. L-scale equations
use log ratios. The beta log-shape correction limit is $10^{-7}$.
Matched physical L-moment discrepancies must be at most $10^{-8}l_2$.
The first-moment check compares the fitted and sample locations relative
to the same observation. This preserves a discrepancy that could disappear
when adding a large common offset to both locations.

Record `MomentDomainError` for an inadmissible estimate or incompatible
data, `PrecisionError` for unresolved numeric range or support and
`ConvergenceError` for solver failures. Preserve the inputs and failure
counts. Do not silently retry with MM. Inspect support even on success.

```python
from pearson_py import PearsonType, fit_with_diagnostics

x = [0, 2, 2, 2, 2]
_, mle = fit_with_diagnostics(x, "MLE", family=PearsonType.X)
_, lm = fit_with_diagnostics(x, "LMOM", family=PearsonType.X)
assert mle.boundary and mle.n_outside == 0
assert lm.n_below == 1
```

## Matched simulation

The [validation program](../pearson_py/tests/estimator_validation.py)
generates 12 specified SciPy scenarios, sample sizes 32 and 256 and
100 replications per size. Each method receives the same observations.
The random generator uses seed components 235, scenario index, sample
size and replicate index. The report keeps each input hash, result or
exception, conditional bias, Monte Carlo standard error of the bias and
root mean squared error (RMSE). All errors are conditional on successful fits.

```sh
python -m pearson_py.tests.estimator_validation > estimation.json
python -m pytest -W error pearson_py/tests/test_family_estimators.py
```

The December 30 local runs with SciPy 1.15.3 and 1.18.1 each returned
4,571 fits in 4,800 attempts. Separate rank-weight and likelihood
calculations confirmed that all 229 rejections were outside the requested
estimator's domain. The program returns a nonzero status for unexpected
outcomes or a group with no successful estimates.

| Scenario | n | MLE successes out of 100 | LMOM successes out of 100 |
|---|---:|---:|---:|
| II, symmetric beta shape 1.05 | 32 | 58 | 53 |
| II, symmetric beta shape 1.05 | 256 | 71 | 68 |
| VIII, symmetric beta shape 0.95 | 32 | 100 | 54 |
| VIII, symmetric beta shape 0.95 | 256 | 100 | 67 |

The other ten scenarios produced 100 successful fits per method and
sample size. In the VIII boundary scenario, 48 and 26 of the 100 MLE
fits landed at the uniform law for the two sizes. For a free exponential
origin, 31 and 51 LMOM fits excluded observations. No MLE did.

For gamma shape 3, scale 2 and fixed origin −1, shape RMSE was 0.800
for MLE and 0.766 for LMOM at size 32, and 0.258 and 0.272 at size 256.
These finite experiments do not establish a general ranking of estimators.
The [numerical tests](../pearson_py/tests/test_family_estimators.py)
separately compare likelihood fits with direct optimization or closed
forms, and L-moments with pairwise distances and integrated SciPy CDFs.
