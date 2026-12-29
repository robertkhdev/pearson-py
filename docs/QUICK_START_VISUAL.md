# Quick reference

Choose an entry point:

```mermaid
flowchart LR
  A[Known four moments] --> B[from_moments]
  C[Observed data] --> D[fit with MM]
  E[Known family parameters] --> F[get_dist]
  B --> G[Frozen-style distribution]
  D --> G
  F --> G
```

```python
import numpy as np
from pearson_py import from_moments

# Positional inputs: mean, variance, skewness, PEARSON kurtosis.
dist = from_moments(0.0, 1.0, 0.0, 3.0)
print(dist.pdf(0.0), dist.ppf(0.95), dist.kind.name)
print(dist.rvs(size=5, random_state=42))
np.testing.assert_allclose(dist.stats(moments="mvsk"), [0, 1, 0, 0])
```

| Need | Use |
|---|---|
| Upper-tail probability / inverse | `sf(x)` / `isf(q)` |
| Mean, variance, skew, excess kurtosis | `stats(moments="mvsk")` |
| Pearson kurtosis from public stats | `stats(moments="k") + 3` |
| Raw fourth moment | `moment(4)` |
| Family identity | `kind.name` |
| Reproducible draws | `rvs(size=..., random_state=42)` |

Use `fit_with_diagnostics(data)` to inspect the MM fit and its support.
For a normal MLE use `fit(data, "MLE", family=PearsonType.NORMAL)`.
See [estimator options](ESTIMATION.md) for L-moments and fixed supports.
Read [the user guide](USER_GUIDE.md) for numerical limits and
[the API reference](API_REFERENCE.md) for family parameter names.
