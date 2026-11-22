# Changelog

## 0.2.0b1 — local research beta candidate

- Recover Type I shapes independently of supplied support and enforce the
  continuous moment domain, including fits to two-point samples.
- Correct beta tail probabilities and logarithms, Student t raw moments,
  lower-endpoint densities, Lomax lower tails, and entropy for Types IX and XII.
- Freeze default parameters in `get_dist`, validate array parameters element
  by element, and verify the initial public Git tree and ancestry.
- Declare the MIT license using SPDX package metadata.

- Standardize public statistics on SciPy excess kurtosis while preserving
  Pearson-kurtosis moment inputs; correct derived raw fourth moments.
- Keep one frozen-style interface across supported SciPy versions.
- Correct negative-skew construction, Type XI scale mapping, Type II boundary
  recovery, and Type VII moment-existence semantics.
- Preserve and extend Type IV normalized quadrature, direct tails, checked
  inversion, and extreme-parameter regression evidence.
- Make nonfinite validation failures explicit and improve independent
  numerical checks.
- Replace stale documentation and examples with executed API recipes;
  document the kurtosis migration and numerical limits.

- Solve Type IV, VI and XII moment construction in mean-centered coordinates;
  a mean large relative to the standard deviation previously returned wrong
  variance, skewness and kurtosis or failed.
- `bounds` now verifies the support implied by the moments and raises on
  disagreement or malformed input instead of being silently ignored.
- Frozen distributions and generators support `pickle`, `copy.copy` and
  `copy.deepcopy`.
- `get_dist` rejects unknown parameter names and non-positive or nonfinite
  `loc`/`scale`; `fit` rejects multidimensional data.
- `MomentDomainError` is also a `ValueError`, and `from_moments` raises it for
  every infeasible-moment failure.
- Coefficient converters return a fresh dictionary on every call.

- Validate release archives against the source inventory.
- Recompute numerical checks from Python reference formulas.

See the [migration notes](MIGRATION.md) and [numerical validation guide](docs/NUMERICAL_VALIDATION.md).
