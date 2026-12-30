# Pearson distributions from moments

This note describes the laws implemented in `pearson_py`. A study should
identify the law by its density or transformation, parameters, support and
orientation. Several type labels can describe the same law. The examples
below use the public [constructor names](API_REFERENCE.md#explicit-family-parameters).

## Inputs and moment conventions

Write $\mu=E[X]$, $v=E[(X-\mu)^2]$, $s=E[(X-\mu)^3]/v^{3/2}$,
$\beta_1=s^2$ and $\beta_2=E[(X-\mu)^4]/v^2$. The constructor accepts
$(\mu,v,s,\beta_2)$, with signed skewness. The public statistic `"k"` gives
excess kurtosis $\beta_2-3$. For example, a normal distribution with mean
2 and variance 9 has Pearson kurtosis 3, excess kurtosis 0 and fourth raw
moment $2^4+6(2^2)9+3(9^2)=475$.

```python
from pearson_py import from_moments

law = from_moments(2, 9, 0, 3)
assert law.stats(moments="k") == 0
assert law.moment(4) == 475
```

For $T=(X-\mu)/\sqrt v$, expanding a square gives

$$
E[(T^2-sT-1)^2]=\beta_2-\beta_1-1.
$$

Equality restricts $T$ to the roots of a quadratic. The continuous models
require a strictly positive gap, finite inputs and $v>0$. A positive gap
alone cannot guarantee numerical resolution of the requested parameters.

## Family definitions

Use $\ell$ for `loc` and $c>0$ for `scale`. Write $B(a,b)$ for a beta
**random variable** on $[0,1]$ with shapes $a,b$ and $G(k)$ for a gamma
random variable with shape $k$ and unit scale. Random variables in a ratio
are independent. The support column includes finite endpoints even where
the density limit is zero or infinite.

| Type | Physical random variable $X$ under `get_dist` | Support | Moment classifier can return it |
|---|---|---|---|
| NORMAL | $\ell+cZ$, standard normal $Z$ | Real line | Yes |
| I | $\ell+cB(a,b)$ | $[\ell,\ell+c]$ | Yes |
| II | $\ell+a(2B(m+1,m+1)-1)$ | $[\ell-a,\ell+a]$ | Yes |
| III | $\ell+\theta G(k)$ | $[\ell,\infty)$ | Yes |
| IV | $\ell+cZ$, density given below | Real line | Yes |
| V | $\ell+\beta/G(m)$ | $[\ell,\infty)$ | Yes |
| VI | $\ell+\theta G(m)/G(n)$ | $[\ell,\infty)$ | Yes |
| VII | $\ell+cZ$, Student $t$ variable $Z$ with $\nu$ degrees of freedom | Real line | Yes |
| VIII | $\ell+a(2B(m,m)-1)$ | $[\ell-a,\ell+a]$ | Yes |
| IX | $\ell-a+aB(1,m)$ | $[\ell-a,\ell]$ | Explicit only |
| X | $\ell+\theta G(1)$ | $[\ell,\infty)$ | Yes |
| XI | $\ell+bG(1)/G(m)$ | $[\ell,\infty)$ | Explicit only |
| XII | $\lambda+\sigma(2B(m,n)-1)$ | $[\lambda-\sigma,\lambda+\sigma]$ | Explicit only |

In XII use `lambda_` and `sigma`. The distribution is bounded. In XI the
Lomax survival function is $(1+(x-\ell)/b)^{-m}$ for $x\ge\ell$.
The [parameter table](API_REFERENCE.md#explicit-family-parameters) gives
all shape constraints, scale aliases and differences from direct generators.

Types I, II, VIII, IX and XII share the beta kernel. If the left shape is
less than one the density tends to infinity at the left endpoint, and if
greater than one it tends to zero. At one the limit is the right shape
divided by the support width. Exchange shapes for the right endpoint.
The symmetric uniform limit belongs to VIII. The explicit XI family is
a special case of VI. Rebuilding IX, XI or XII from finite moments can
therefore change the label while preserving the distribution.

```python
import numpy as np
from pearson_py import PearsonType, from_moments, get_dist

original = get_dist(PearsonType.IX, m=0.5, a=2, loc=3)
mu, var, skew, excess = original.stats("mvsk")
rebuilt = from_moments(mu, var, skew, excess + 3)
assert rebuilt.kind is PearsonType.I
np.testing.assert_allclose(rebuilt.support(), [1, 3])
x = np.array([1.25, 2, 2.75])
np.testing.assert_allclose(rebuilt.sf(x), np.sqrt((3 - x) / 2), rtol=1e-12)
```

## Classification and recovery

The [classifier](../pearson_py/core/_classify.py) uses an absolute comparison
tolerance $\epsilon=10^{-8}$ by default. The comparisons have different
scales. They describe the implementation's branch decisions and carry no
statistical confidence interpretation. A user-supplied `classify_type`
tolerance affects only that call. `from_moments` uses the default.

For $|s|<\epsilon$, apply the following tests in order.

1. If $|\beta_2-3|<\epsilon$, choose NORMAL.
2. Below 3, choose VIII for $\beta_2\le 1.8+\epsilon$ and II otherwise.
   Within the closed band $[1.8-\epsilon,1.8+\epsilon]$ the recovered law
   is uniform. Elsewhere the symmetric beta shape is
   $p=3(\beta_2-1)/(2(3-\beta_2))$ and the half-width is
   $\sqrt{v(2p+1)}$. The parameter `m` is $p-1$ in II and $p$ in VIII.
3. Above 3, choose VII with $\nu=4+6/(\beta_2-3)$ and
   $c=\sqrt{v(\nu-2)/\nu}$. The recovered degrees of freedom must exceed
   four and reproduce the supplied Pearson kurtosis to relative tolerance
   $10^{-12}$. Otherwise the constructor raises `PrecisionError`.

For the asymmetric branch let

$$
A=4\beta_2-3\beta_1,\qquad H=2\beta_2-3\beta_1-6.
$$

If $|H|<\epsilon$, the gamma line takes priority. The classifier chooses X
when both $|\beta_1-4|<\epsilon$ and $|\beta_2-9|<\epsilon$, and III
otherwise. For III, $k=4/\beta_1$ and $\theta=\sqrt{v/k}$. The right-tailed
location is $\mu-k\theta$. For X use $k=1$.

Away from that line the criterion is

$$
\kappa=\frac{\beta_1(\beta_2+3)^2}{4AH}.
$$

On the admissible domain $A>0$. A negative criterion selects I.
For positive values, $|\kappa-1|\le\epsilon$ selects V first, then values
below one select IV and values above one select VI. At a numerically zero
criterion the sign of the denominator distinguishes the negative and
positive regions. Extreme inputs can overflow intermediate expressions.

For I the sum of shapes is
$a+b=3(\beta_2-1-\beta_1)/(3+1.5\beta_1-\beta_2)$. Skewness fixes their
ratio and order. Write $t=a+b$ and $R=|s|(t+2)/(2\sqrt{t+1})$. Then
$u=(R+\sqrt{R^2+4})/2$ equals $\sqrt{\max(a,b)/\min(a,b)}$.
For positive skew $p=a/t=1/(1+u^2)$ and for negative skew
$p=1-1/(1+u^2)$. The width is
$\sqrt{v(a+b+1)/(p(1-p))}$ and the lower endpoint is $\mu-cp$ with
$c$ equal to that width. This construction also works when the coefficient
normalization below is singular.

For III, V, VI and X with negative skewness, the library first constructs
a right-tailed $Y$ of mean $-\mu$ and skewness $|s|$, then returns
$X=-Y$. Thus $F_X(x)=S_Y(-x)$ and $Q_X(p)=-\operatorname{isf}_Y(p)$.
Negation preserves small distances from an endpoint near zero.
The family label stays the same. Record the sign and support in any study.

## Density equation and raw moments

The [coefficient conversion](../pearson_py/param_conversion.py) takes
**standard deviation** $\sqrt v$ as its second argument. For $y=x-\mu$
write $D=10\beta_2-12\beta_1-18$ and

$$
b_0=vA/D,\qquad b_1=\sqrt v\,s(\beta_2+3)/D,\qquad b_2=H/D.
$$

In centered coordinates the log-density derivative on the interior is

$$
\frac{d}{dx}\log f(x)=\frac{-y-b_1}{b_0+b_1 y+b_2 y^2}.
$$

The function expands this expression in powers of $x$. It rejects
$|D|<10^{-15}$. For example, a uniform distribution has $D=0$ and
remains constructible through VIII. The IV and VI builders work with
centered coefficients to avoid cancellation from a large location shift.

### Recovering the unbounded asymmetric laws

For IV use the signed $b_1$ above. Completing the square gives

$$
m=\frac{1}{2b_2},\qquad
\ell=\mu-\frac{b_1}{2b_2},\qquad
c=\frac{\sqrt{4b_0b_2-b_1^2}}{2b_2},\qquad
\nu=-\frac{b_1(1-2b_2)}{2b_2^2 c}.
$$

For V and VI the following formulas give the right-tailed law before
any reflection. Use $|s|$ to compute the coefficients for VI.

- **V.** With $g=|s|/4$, take
  $m=(6g^2+1+\sqrt{4g^2+1})/(2g^2)$.
  The inverse-gamma scale is $\beta=(m-1)\sqrt{v(m-2)}$ and
  $\ell=\mu-\beta/(m-1)$.
- **VI.** Set $d=\sqrt{b_1^2-4b_0 b_2}$ and
  $L=-2b_0/(b_1+d)$. This form of the larger centered root avoids
  subtracting nearly equal values near the gamma line. Set
  $\theta=d/b_2$, $\ell=\mu+L$ and $r=-L/\theta$.
  The shapes are $n=2+\theta^2 r(r+1)/v$ and $m=r(n-1)$.

### Raw moment recurrence

For raw moments, the [implementation](../pearson_py/core/_raw_moments.py)
uses a quadratic kernel in physical coordinates. For moment fits close
to an integer cutoff, the [input moments](NUMERICAL_VALIDATION.md#calculation-of-raw-moments)
preserve the precision lost when rounding a fitted shape.
For $Q(x)=a+bx+cx^2$ and $(Qf)'=(h-dx)f$, integrate the derivative of
$x^r Qf$ where the boundary terms vanish. With $M_j=E[X^j]$ and $M_0=1$,

$$
(d-rc)M_{r+1}=(h+rb)M_r+raM_{r-1}.
$$

Omit the last term for $r=0$. The library checks
[moment existence](API_REFERENCE.md#raw-moments-and-sampling) before
using the recurrence. It keeps integer ratios until the final conversion
to float64. An explicitly specified heavy-tailed law can have a density
and quantiles even when four finite moments do not exist.

## Type IV normalization and inversion

For $z=(x-\ell)/c$ the standardized Type IV density is

$$
g(z)=C(1+z^2)^{-m}\exp(-\nu\arctan z),\qquad
C=\frac{2^{2m-2}|\Gamma(m+i\nu/2)|^2}{\pi\Gamma(2m-1)}.
$$

The physical density is $g(z)/c$. The [reference](../pearson_py/tests/public_reference_cases.py)
uses this constant and integrates with $z=\tan t$. The angular kernel
is $\cos^{2m-2}(t)\exp(-\nu t)$ on $(-\pi/2,\pi/2)$.

The [runtime](../pearson_py/types/type4_general.py) instead normalizes
numerically in $u=\operatorname{asinh}(z)$. Including the Jacobian gives
the log kernel $-(2m-1)\log\cosh u-\nu\arctan(\sinh u)$. Its mode solves
$\sinh u=-\nu/(2m-1)$. The algorithm centers and rescales around that
mode, integrates relative to the peak, and evaluates the requested tail.
It checks a candidate inverse against quadrature and uses a bracketed
root solve when needed. Unresolved integration or an unrepresentable
quantile requires attention to the [numerical limits](NUMERICAL_VALIDATION.md#float64-boundaries-and-type-iv).

## Estimation and reporting

The default `fit` and `fit_with_diagnostics` method is MM. For specified
families, see [likelihood and L-moment equations](ESTIMATION.md#estimating-equations).
For MM, with
$m_j=n^{-1}\sum_i(x_i-\bar x)^j$, the targets are $\bar x$, either
$n m_2/(n-1)$ (default) or $m_2$ (`empirical`), $m_3/m_2^{3/2}$ and
$m_4/m_2^2$. Document the convention, any adopted endpoints, fitted
minus target moments, and observations beyond support. Matching four
moments does not ensure that every observation has positive density.
The [bootstrap example](TUTORIALS.md#bootstrap-family-selection) illustrates
sensitivity of family selection to resampling.

Use the [error tables](ACCURACY_0.2.0rc1_2026-12-30.md) to identify relevant
tested cases. Report additional checks for your parameters and tail levels.
Save the [software citation and build identity](../README.md#citing-the-software)
with the analysis.
