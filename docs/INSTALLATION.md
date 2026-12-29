# Installation and troubleshooting

## Source installation

For this prerelease, start in the extracted 0.2.0b2 source directory.
The [repository](https://github.com/robertkhdev/pearson-py) can contain a
different revision. Record the archive digest or exact commit used.
The [reproduction procedure](NUMERICAL_VALIDATION.md#reproducing-an-installed-build)
uses a separate wheel installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
```

On Windows activate with `.venv\Scripts\activate`. Python >=3.11 is required;
CI targets 3.11–3.13. Dependencies are NumPy >=1.26 and SciPy >=1.15, subject
to each dependency's Python compatibility. Matplotlib is optional for plotting
examples; development tools are in the `dev` extra.

```bash
python -m pip install -e ".[dev]"
python -m pip install matplotlib  # optional plotting/notebook examples
```

## Verification

Run this from a directory outside the source checkout after installation:

```python
import numpy as np
import pearson_py
from pearson_py import from_moments

print(pearson_py.__version__, pearson_py.__file__)
dist = from_moments(0.0, 1.0, 0.0, 3.0)
np.testing.assert_allclose(dist.pdf(0), 1 / np.sqrt(2 * np.pi))
assert dist.stats(moments="k") == 0.0  # excess kurtosis
assert dist.moment(4) == 3.0
assert dist.rvs(size=(2, 3), random_state=42).shape == (2, 3)
```

The source tree can mask a broken installed package. CI builds a wheel and
source distribution, installs the wheel outside the tree, and runs an
independent artifact smoke test.

## Troubleshooting

- **Import fails:** use the same interpreter for installation and execution;
  inspect `python -m pip show pearson-py` and `pearson_py.__file__`.
- **MomentDomainError:** check finite numbers, positive variance, and Pearson
  kurtosis inputs. Normal inputs are `(mean, variance, 0, 3)`. Use the public
  classifier rather than an approximate homemade domain check.
- For `UnsupportedTypeError` on `MLE` or `LMOM`, verify that the build
  supports the method and that you supplied an [admissible family](ESTIMATION.md#admissible-models).
  Select `MM` for automatic four-moment family selection.
- **Nonfinite observations:** investigate their cause before excluding them.
- **Endpoint precision warning:** examine the reported support-resolution
  condition and choose probabilities appropriate to float64 precision.
- **Slow Type IV batches or sampling:** quantify the actual workload with
  `docs/examples/benchmark_type4_iv.py`; integration and checked inversion
  are more expensive than standard closed-form SciPy families.

```python
from pearson_py import from_moments
from pearson_py.exceptions import MomentDomainError

try:
    from_moments(0.0, -1.0, 0.0, 3.0)
except MomentDomainError as exc:
    print(type(exc).__name__, str(exc))
else:
    raise AssertionError("negative variance must fail")
```

## Reporting a numerical issue

Include Python, NumPy, SciPy and package versions, the exact constructor and
parameters, the method/input producing the result, any warnings, and the
independent expected result with its source or calculation. Preserve failing
inputs and report a minimal reproduction. Do not suppress warnings or replace
NaNs merely to make a comparison pass.

See [the contributor guide](../CONTRIBUTING.md) for validation commands and
[the API reference](API_REFERENCE.md) for input/output conventions.
