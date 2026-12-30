# Changelog

## 0.2.0rc1 (release candidate)

- Preserve inverse gamma log probabilities and Student t densities, tails
  and quantiles beyond the range of intermediate float64 calculations.
- Invert beta-prime tails in beta log odds. Use scaled integrals for
  concentrated shapes and retain small gamma coordinates when rescaling.
- Recover representable normal, gamma and exponential tail probabilities
  and scaled densities. Preserve physical distances for Lomax log tails
  and correct bounded beta probabilities near an endpoint.
- Seeded Type VI and VII draws can differ slightly from 0.2.0b2 after
  the inverse corrections. See the [migration guide](MIGRATION.md).
- Add high-precision checks across all 13 families and focused regressions
  for scalar, broadcast, affine and moment-based evaluations.

## 0.2.0b2 (prerelease)

- Preserve endpoint distances in reflected one-sided laws, including gamma
  probabilities, inverse probabilities and random draws.
- Evaluate concentrated beta tails by scaled integration. Recover gamma
  and beta-prime log probabilities beyond ordinary probability underflow.
- Reject Type VII moment fits when the degrees of freedom cannot reproduce
  the requested finite kurtosis in float64.
- Resolve the uniform L-moment boundary for Types II and VIII and check
  fitted locations before a large common offset can hide an error.
- Add endpoint-relative quantiles and CDF and survival evaluation for frozen
  Types I, II, VIII, IX and XII. The new `EndpointQuantile` retains the
  physical distance and its logarithm when the float64 value hits a bound.

- Add `moment_exists` and `moment_existence_limit` to frozen laws. Check
  integer tail cutoffs before moment recovery rounding can produce spurious
  finite values. Ambiguous orders warn by default and raise in strict mode.
- Fall back to direct Type IV quantile integration when the optional ODE
  solver encounters invalid arithmetic or returns nonfinite values.

- Reproduce the numerical grid and matched estimator study from an
  installed distribution with a separate source archive. Check the
  runtime inventory and record the parameter estimates and report digests.
- Check for duplicate wheel or source archive members and ambiguous
  source roots before installation.

- Add a methods note with all 13 family definitions, software citation
  metadata, executable migration examples and versioned numerical error
  tables. Generate the tables from checked schema 2 validation reports.
- Evaluate fixed-shape arrays in batches where supported. Retain individual
  beta tail and inverse checks for difficult points. The benchmark example
  now emits schema version 2 with separate construction, scalar and array
  timings, numerical checks, code hashes and failed measurements.
- Add maximum likelihood and L-moment fits for nine specified families,
  with solver diagnostics, support checks and a reproducible simulation.
  Both require `family` and identifying bounds where applicable.
- **Fitting compatibility changes**. Use `MM` for the ordinary estimates
  previously returned by `LMOM`. Type I MM support verification leaves the law
  unchanged by default. Use `adopt_bounds=True` to adopt verified endpoints.
- Add `fit_with_diagnostics` with sample and fitted moments, signed residuals,
  classification margins and counts outside the fitted support. For MM, both fitting
  functions accept `convention="empirical"` for variance divisor n. The default
  `"sample"` retains n−1. The shape ratios always use divisor n.
- Center and rescale samples before taking powers. Reject masked observations,
  nonnumeric or complex arrays and unresolved float64 moment fits explicitly.
  Reorder variance calculations in Types I, II, VII and VIII to avoid
  intermediate overflow.
- Export `FrozenPearson` as the typed interface for `get_dist`, `from_moments`
  and `fit`. Preserve assigned random streams through pickling. Share a
  bounded cache of 128 scalar parameter sets per family.
- **Compatibility change**. Supply only one name for each scale or location
  in `get_dist`. Duplicate names raise `ValueError` even for equal values.
  Frozen construction now rejects invalid or incompatible parameter arrays.
- Require a finite positive `classify_type` tolerance. Narrow the Type VIII
  uniform recovery band from `1e-6` to `1e-8` and enforce `0 < m <= 1` on
  explicit shapes.
- Distinguish unresolved support and Type IV coordinates (`PrecisionError`)
  from failed quadrature and inversion (`ConvergenceError`). Export
  `PearsonPrecisionWarning` and `BetaQuantilePrecisionWarning`.
- Compute raw moments from a common Pearson recurrence with exact intermediate
  arithmetic. Apply the moment existence rule before evaluating the recurrence,
  including after reflection. Stabilize Type VI parameter recovery near the
  gamma boundary and the calculation of excess kurtosis.
- Correct large-shape gamma and beta densities. Resolve the angular
  transition in Type IV tails near the integrability limit. Scale tiny Type IV tails
  before converting to ordinary probabilities.
- Evaluate bounded densities and inverse transforms from physical endpoint
  distances. Sampling from a bounded moment fit can produce a different
  sequence for the same seed. Precision warnings now include the attainable
  probability bracket for public bounded inverses.
- Expand the 104-case validation report to include raw moments through order
  twelve, direct and logarithmic tails, and seeded sampling. Report schema 2
  records thresholds, cases, warnings, failures, source hashes and worst errors.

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
