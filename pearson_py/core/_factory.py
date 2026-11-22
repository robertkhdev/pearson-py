"""
Core factory module for creating Pearson distributions.
"""

import inspect
import math
import warnings
from enum import Enum
from typing import Any, TypeAlias

import numpy as np
from scipy import stats

# Public distributions expose the frozen rv_continuous protocol.
ContinuousDistribution: TypeAlias = Any
SpecParams: TypeAlias = dict[str, Any]


class _SpecDelegatingFrozenDistribution:
    """Wrap a frozen SciPy distribution while delegating numeric methods to a spec instance."""

    def __init__(self, dist: Any, spec: Any):
        self._dist = dist
        self._spec = spec
        self.kind = getattr(dist, "kind", getattr(spec, "kind", None))

    def __getattr__(self, item: str) -> Any:
        # copy/pickle probe attributes on an instance whose __dict__ is not
        # populated yet; forwarding those lookups would recurse forever.
        if item in {"_dist", "_spec"}:
            raise AttributeError(item)
        return getattr(self._dist, item)

    def _vectorize_scalar_method(self, name: str, vector_name: str | None = None):
        scalar = getattr(self._spec, name, None)
        vector = getattr(self._spec, vector_name, None) if vector_name else None

        if scalar is None:
            if name == "logpdf":
                return lambda value: np.log(self.pdf(value))
            if name == "sf":
                return lambda value: 1.0 - self.cdf(value)
            if name == "isf":
                return lambda value: self.ppf(1.0 - np.asarray(value, dtype=float))
            raise AttributeError(name)

        def method(value):
            arr = np.asarray(value, dtype=float)
            if arr.shape == ():
                return scalar(float(arr))
            if vector is not None:
                return vector(arr)
            return np.vectorize(lambda item: scalar(float(item)), otypes=[float])(arr)

        return method

    def pdf(self, x):
        return self._vectorize_scalar_method("pdf", "pdf_vec")(x)

    def cdf(self, x):
        return self._vectorize_scalar_method("cdf", "cdf_vec")(x)

    def ppf(self, q):
        return self._vectorize_scalar_method("ppf", "ppf_vec")(q)

    def logpdf(self, x):
        return self._vectorize_scalar_method("logpdf", "logpdf_vec")(x)

    def sf(self, x):
        return self._vectorize_scalar_method("sf", "sf_vec")(x)

    def isf(self, q):
        return self._vectorize_scalar_method("isf", "isf_vec")(q)

    def logcdf(self, x):
        return self._vectorize_scalar_method("logcdf")(x)

    def logsf(self, x):
        return self._vectorize_scalar_method("logsf")(x)

    def mean(self):
        return self._spec.mean()

    def var(self):
        return self._spec.var()

    def std(self):
        return np.sqrt(self.var())

    def entropy(self):
        return self._spec.entropy()

    def rvs(self, size=None, random_state=None):
        return self._spec.rvs(size=size, random_state=random_state)

    def moment(self, order):
        if not np.isscalar(order):
            raise ValueError("Moment order must be a nonnegative integer")
        scalar_order: Any = order
        if not np.isfinite(scalar_order) or int(scalar_order) != scalar_order or scalar_order < 0:
            raise ValueError("Moment order must be a nonnegative integer")
        order = int(scalar_order)
        if hasattr(self._spec, "moment"):
            return self._spec.moment(order)
        if order == 0:
            return 1.0
        mean = np.longdouble(self.mean())
        if order == 1:
            return float(mean)
        if order <= 4:
            variance = np.longdouble(self.var())
            central = [np.longdouble(1), np.longdouble(0), variance]
            if order >= 3:
                central.append(np.longdouble(self._spec.skew()) * np.sqrt(variance) * variance)
            if order == 4:
                central.append(np.longdouble(self._spec.kurt()) * variance * variance)
            # A centered divergent even moment does not require undefined
            # lower odd moments; skip terms whose coefficient is exactly zero.
            terms = [
                math.comb(order, k) * mean ** (order - k) * central[k]
                for k in range(order + 1)
                if central[k] != 0 and not (mean == 0 and k < order)
            ]
            return float(sum(terms))
        return self._dist.moment(order)

    def support(self):
        return self._spec._get_support()

    def stats(self, *, moments: str = "mv"):
        functions = {
            "m": self._spec.mean,
            "v": self._spec.var,
            "s": self._spec.skew,
            "k": lambda: self._spec.kurt() - 3.0,
        }
        ordered = tuple(functions[ch]() for ch in "mvsk" if ch in moments)
        return ordered[0] if len(ordered) == 1 else ordered


def _attach_spec_instance_methods(dist: Any, spec: Any) -> Any:
    """Wrap a frozen SciPy distribution so public numeric methods use the full spec instance."""
    return _SpecDelegatingFrozenDistribution(dist, spec)


def _iter_param_defs(spec_cls: Any) -> tuple[dict[str, Any], ...]:
    return tuple(p for p in getattr(spec_cls, "parameters", ()) if isinstance(p, dict))


def _iter_param_names(spec_cls: Any) -> tuple[str, ...]:
    names: list[str] = []
    for pdef in _iter_param_defs(spec_cls):
        name = pdef.get("name")
        if isinstance(name, str):
            names.append(name)
    return tuple(names)


def _zip_param_names(names: tuple[str, ...], values: tuple[Any, ...]) -> SpecParams:
    return {name: value for name, value in zip(names, values, strict=False)}


class PearsonType(Enum):
    """Enumeration of Pearson distribution types."""

    NORMAL = 0
    I = 1  # noqa: E741 - Pearson family names, not an ambiguous identifier
    II = 2
    III = 3
    IV = 4
    V = 5
    VI = 6
    VII = 7
    VIII = 8
    IX = 9
    X = 10
    XI = 11
    XII = 12


def _rebuild_generator(spec_cls: Any) -> Any:
    """Recreate the unfrozen generator for ``spec_cls`` (pickle/copy support)."""
    return _PearsonRvContinuous(spec_cls).rv


def _validate_class_params(spec_cls: Any, params: SpecParams) -> None:
    """Reject unknown or out-of-domain explicit parameters before SciPy sees them."""
    known = _iter_param_names(spec_cls)
    unknown = sorted(set(params) - set(known) - {"loc", "scale"})
    if unknown:
        kind = getattr(getattr(spec_cls, "kind", None), "name", spec_cls.__name__)
        raise TypeError(
            f"Unexpected parameter(s) {', '.join(map(repr, unknown))} for Pearson type "
            f"{kind}; valid parameters are {', '.join(map(repr, known))}"
        )
    for name, value in params.items():
        for item in np.asarray(value).flat:
            spec_cls._validate_param_values({name: item})


def _validate_affine_params(dist_params: SpecParams) -> None:
    """Frozen SciPy objects turn a bad loc/scale into NaN results; raise instead."""
    loc = dist_params.get("loc", 0.0)
    scale = dist_params.get("scale", 1.0)
    if not np.all(np.isfinite(loc)):
        raise ValueError(f"Parameter 'loc' must be finite, got {loc!r}")
    if not (np.all(np.isfinite(scale)) and np.all(np.asarray(scale) > 0)):
        raise ValueError(f"Parameter 'scale' must be positive and finite, got {scale!r}")


def build_distribution(spec_instance_or_class, **params: Any) -> ContinuousDistribution:
    """Build one frozen-style public protocol on every supported SciPy version.

    A bare class returns an unfrozen generator. Explicit parameters or a spec
    instance return a frozen distribution. New-style ContinuousDistribution
    conversion is deliberately separate from this public interface.
    """
    # Resolve spec class + parameter dict
    is_instance = not inspect.isclass(spec_instance_or_class)
    spec_params: SpecParams

    if not is_instance:
        spec_cls = spec_instance_or_class
        spec_params = dict(params)
        _validate_class_params(spec_cls, spec_params)
    else:
        spec = spec_instance_or_class
        spec_cls = spec.__class__
        spec_params = {}
        for pdef in _iter_param_defs(spec_cls):
            name = pdef.get("name")
            if isinstance(name, str) and hasattr(spec, name):
                spec_params[name] = getattr(spec, name)

    # Fill defaults for any missing parameters
    for pdef in _iter_param_defs(spec_cls):
        name = pdef.get("name")
        if not isinstance(name, str):
            continue
        if name not in spec_params and "default" in pdef:
            spec_params[name] = pdef["default"]

    dist_params = _PearsonRvContinuous.map_params_for_dist(spec_cls, spec_params)
    rv = _PearsonRvContinuous(spec_cls)
    if not is_instance and not params:
        return rv.rv
    _validate_affine_params(dist_params)
    dist = rv.rv(**dist_params)
    if is_instance:
        if isinstance(dist, _SpecDelegatingFrozenDistribution):
            dist._spec = spec
        else:
            dist = _attach_spec_instance_methods(dist, spec)
    dist.kind = getattr(spec_cls, "kind", None)
    return dist


class _PearsonRvContinuous:
    """`rv_continuous` adapter for a Pearson spec class (SciPy 1.15 compatible)."""

    def __init__(self, spec_cls):
        self._spec_cls = spec_cls

        # Determine which parameters are shape parameters
        if hasattr(spec_cls, "scipy_shapes"):
            self._spec_param_names: tuple[str, ...] = tuple(spec_cls.scipy_shapes)
        else:
            self._spec_param_names = _iter_param_names(spec_cls)

        self._shape_param_names: tuple[str, ...] = tuple(
            self._map_param_name(n) for n in self._spec_param_names
        )
        shapes = ", ".join(self._shape_param_names)

        # Capture for closure
        spec_param_names = self._spec_param_names

        # Cache for specs
        spec_cache: dict[tuple[Any, ...], Any] = {}

        def get_spec(**params: Any) -> Any:
            # Convert 0-d arrays to scalars to ensure hashability and compatibility
            clean_params: SpecParams = {}
            for k, v in params.items():
                if hasattr(v, "shape") and v.shape == ():
                    clean_params[k] = v.item()
                else:
                    clean_params[k] = v

            key = tuple(clean_params.get(name) for name in spec_param_names)
            try:
                hash(key)
            except Exception:
                return spec_cls(**clean_params)

            if key not in spec_cache:
                spec_cache[key] = spec_cls(**clean_params)
            return spec_cache[key]

        def make_params(args: tuple[Any, ...]) -> SpecParams:
            return _zip_param_names(spec_param_names, args)

        class _RV(stats.rv_continuous):
            def __reduce__(self):
                # The class is created per spec inside this closure, so it
                # cannot be pickled by reference; rebuild it from the
                # importable spec class instead.
                return (_rebuild_generator, (spec_cls,))

            def freeze(self, *args, **kwds):
                frozen = super().freeze(*args, **kwds)
                if spec_cls.kind == PearsonType.IV:
                    shapes, loc, scale = self._parse_args(*args, **kwds)
                    if all(np.ndim(value) == 0 for value in (*shapes, loc, scale)):
                        spec = spec_cls(**make_params(shapes), loc=float(loc), scale=float(scale))
                        return _attach_spec_instance_methods(frozen, spec)
                return frozen

            def _physical_beta(self, x, args, kwds, *, survival=False, logarithmic=False):
                # Work in physical support coordinates: subtracting loc and then
                # adding a half-width can erase representable endpoint increments.
                from ..types._beta_numerics import physical_beta_probability

                shape_args, loc, scale = self._parse_args(*args, **kwds)

                def evaluate(value, *values):
                    shapes, location, factor = values[:-2], values[-2], values[-1]
                    if not (np.isfinite(location) and np.isfinite(factor) and factor > 0):
                        return math.nan
                    spec = get_spec(**_zip_param_names(spec_param_names, shapes))
                    kind = spec.kind
                    if kind == PearsonType.I:
                        a, b = spec.a, spec.b
                    elif kind == PearsonType.II:
                        a = b = spec.m + 1
                    elif kind == PearsonType.VIII:
                        a = b = spec.m
                    elif kind == PearsonType.IX:
                        a, b = 1.0, spec.m
                    else:
                        a, b = spec.m, spec.n
                    lower, upper = spec._get_support()
                    physical_lower = location + factor * lower
                    width = factor * (upper - lower)
                    physical_upper = location + factor * upper
                    return physical_beta_probability(
                        a,
                        b,
                        value,
                        physical_lower,
                        width,
                        upper=physical_upper,
                        survival=survival,
                        logarithmic=logarithmic,
                    )

                result = np.vectorize(evaluate, otypes=[float])(x, *shape_args, loc, scale)
                return result.item() if result.shape == () else result

            def cdf(self, x, *args, **kwds):
                if spec_cls.kind in {
                    PearsonType.I,
                    PearsonType.II,
                    PearsonType.VIII,
                    PearsonType.IX,
                    PearsonType.XII,
                }:
                    return self._physical_beta(x, args, kwds)
                return super().cdf(x, *args, **kwds)

            def sf(self, x, *args, **kwds):
                if spec_cls.kind in {
                    PearsonType.I,
                    PearsonType.II,
                    PearsonType.VIII,
                    PearsonType.IX,
                    PearsonType.XII,
                }:
                    return self._physical_beta(x, args, kwds, survival=True)
                return super().sf(x, *args, **kwds)

            def logcdf(self, x, *args, **kwds):
                if spec_cls.kind in {
                    PearsonType.I,
                    PearsonType.II,
                    PearsonType.VIII,
                    PearsonType.IX,
                    PearsonType.XII,
                }:
                    return self._physical_beta(x, args, kwds, logarithmic=True)
                return super().logcdf(x, *args, **kwds)

            def logsf(self, x, *args, **kwds):
                if spec_cls.kind in {
                    PearsonType.I,
                    PearsonType.II,
                    PearsonType.VIII,
                    PearsonType.IX,
                    PearsonType.XII,
                }:
                    return self._physical_beta(x, args, kwds, survival=True, logarithmic=True)
                return super().logsf(x, *args, **kwds)

            def _refine_physical_quantiles(self, q, proposed, args, kwds, *, survival=False):
                if spec_cls.kind not in {
                    PearsonType.I,
                    PearsonType.II,
                    PearsonType.VIII,
                    PearsonType.IX,
                    PearsonType.XII,
                }:
                    return proposed
                from ..types._beta_numerics import (
                    BetaQuantilePrecisionWarning,
                    best_representable_quantile,
                    beta_ppf_roundtrip_tolerance,
                    beta_ppf_warning_threshold,
                )

                shape_args, loc, scale = self._parse_args(*args, **kwds)

                def refine(probability, value, *values):
                    if not (0 < probability < 1 and np.isfinite(value)):
                        return value
                    shapes, location, factor = values[:-2], values[-2], values[-1]
                    kw = {"loc": location, "scale": factor}
                    method = self.sf if survival else self.cdf
                    error = abs(float(method(value, *shapes, **kw)) - probability)
                    tolerance = min(
                        beta_ppf_roundtrip_tolerance(probability),
                        1e-9 * min(probability, 1 - probability),
                    )
                    if error <= tolerance:
                        return value
                    lower, upper = self.support(*shapes, **kw)
                    if survival:
                        value = -best_representable_quantile(
                            probability,
                            -upper,
                            -lower,
                            lambda point: float(self.sf(-point, *shapes, **kw)),
                        )
                    else:
                        value = best_representable_quantile(
                            probability,
                            lower,
                            upper,
                            lambda point: float(self.cdf(point, *shapes, **kw)),
                        )
                    error = abs(float(method(value, *shapes, **kw)) - probability)
                    if error > beta_ppf_warning_threshold(probability):
                        warnings.warn(
                            f"Beta quantile float64_resolution=between_adjacent_support_floats; probability={probability}, error={error}",
                            BetaQuantilePrecisionWarning,
                            stacklevel=4,
                        )
                    return value

                result = np.vectorize(refine, otypes=[float])(q, proposed, *shape_args, loc, scale)
                return result.item() if result.shape == () else result

            def _public_quantile(self, q, args, kwds, *, survival=False):
                from ..types._beta_numerics import BetaQuantilePrecisionWarning

                function = super().isf if survival else super().ppf
                if spec_cls.kind not in {
                    PearsonType.I,
                    PearsonType.II,
                    PearsonType.VIII,
                    PearsonType.IX,
                    PearsonType.XII,
                }:
                    return function(q, *args, **kwds)
                # A warning about the standardized grid need not apply to the
                # physical grid. Assess precision after the outer affine map.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", BetaQuantilePrecisionWarning)
                    result = function(q, *args, **kwds)
                return self._refine_physical_quantiles(q, result, args, kwds, survival=survival)

            def ppf(self, q, *args, **kwds):
                return self._public_quantile(q, args, kwds)

            def isf(self, q, *args, **kwds):
                return self._public_quantile(q, args, kwds, survival=True)

            def _get_support(self, *args):
                params = make_params(args)
                # Check for arrays (vectorization support)
                if any(np.ndim(v) > 0 for v in params.values()):

                    def get_limits(*args_values: Any):
                        p = _zip_param_names(spec_param_names, args_values)
                        # Use get_spec to benefit from caching if args_values are scalars
                        return get_spec(**p)._get_support()

                    vfunc = np.vectorize(get_limits, otypes=[float, float])
                    # Unpack args for vectorize
                    inputs = [params[n] for n in spec_param_names]
                    return vfunc(*inputs)

                spec = get_spec(**params)
                return spec._get_support()

            def _argcheck(self, *args):
                # Validate shape parameters against the spec's declared
                # constraint metadata. Note SciPy also calls _get_support
                # (which constructs the spec and raises ValueError) before
                # honoring this mask, so invalid frozen construction still
                # raises; this mask covers SciPy paths that consult it first.
                if not args:
                    return True

                def check(*values: Any) -> bool:
                    return spec_cls._check_param_values(
                        **_zip_param_names(spec_param_names, values)
                    )

                if all(np.ndim(v) == 0 for v in args):
                    return check(*(float(np.asarray(v)) for v in args))
                return np.vectorize(check, otypes=[bool])(*args)

            def _open_support_mask(self, x, *args):
                # Some Pearson types (e.g., Type I) are defined on closed bounds.
                # Allow CDF evaluation exactly at the support edges for those types.
                if getattr(spec_cls, "closed_support", False):
                    a, b = self._get_support(*args)
                    return (x >= np.asarray(a)) & (x <= np.asarray(b))
                return super()._open_support_mask(x, *args)

            def moment(self, order, *args, **kwds):
                if spec_cls.kind != PearsonType.VII:
                    return super().moment(order, *args, **kwds)
                shapes, loc, scale = self._parse_args(*args, **kwds)

                def evaluate(nu, location, factor):
                    if not (nu > 0 and factor > 0 and np.isfinite([nu, location, factor]).all()):
                        return math.nan
                    return spec_cls(nu=nu, loc=location, scale=factor).moment(order)

                result = np.vectorize(evaluate, otypes=[float])(*shapes, loc, scale)
                return result[()]

            def _munp(self, order, *args):
                def evaluate(*shapes):
                    spec = get_spec(**_zip_param_names(spec_param_names, shapes))
                    if spec.kind in {PearsonType.V, PearsonType.VI, PearsonType.XI}:
                        power = spec.n if spec.kind == PearsonType.VI else spec.m
                        if order >= power:
                            return math.inf
                    if hasattr(spec, "moment"):
                        return spec.moment(order)
                    return super(_RV, self)._munp(order, *shapes)

                return np.vectorize(evaluate, otypes=[float])(*args) if args else evaluate()

            def _stats(self, *args, **kwds):
                params = make_params(args)
                # Check for arrays (vectorization support)
                if any(np.ndim(v) > 0 for v in params.values()):

                    def get_stats(*args_values: Any):
                        p = _zip_param_names(spec_param_names, args_values)
                        spec = get_spec(**p)
                        return spec.mean(), spec.var(), spec.skew(), spec.kurt() - 3.0

                    vfunc = np.vectorize(get_stats, otypes=[float, float, float, float])
                    inputs = [params[n] for n in spec_param_names]
                    return vfunc(*inputs)

                spec = get_spec(**params)
                return spec.mean(), spec.var(), spec.skew(), spec.kurt() - 3.0

            def _pdf(self, x, *args):
                params = make_params(args)
                x_arr = np.asarray(x)

                if x_arr.shape == () and all(np.asarray(v).shape == () for v in params.values()):
                    return get_spec(**params).pdf(float(x_arr))

                def f(xi, *pi):
                    spec = get_spec(**_zip_param_names(spec_param_names, pi))
                    return spec.pdf(float(xi))

                return np.vectorize(f, otypes=[float])(
                    x_arr, *[np.asarray(params[n]) for n in spec_param_names]
                )

            def _evaluate(self, method, x, args):
                params = make_params(args)

                def evaluate(value, *shapes):
                    spec = get_spec(**_zip_param_names(spec_param_names, shapes))
                    function = getattr(spec, method, None)
                    if function is not None:
                        return function(float(value))
                    if method == "logcdf":
                        with np.errstate(divide="ignore", invalid="ignore"):
                            return np.log(spec.cdf(float(value)))
                    if method == "logsf":
                        with np.errstate(divide="ignore", invalid="ignore"):
                            return np.log(spec.sf(float(value)))
                    raise AttributeError(method)

                return np.vectorize(evaluate, otypes=[float])(
                    np.asarray(x), *[np.asarray(params[n]) for n in spec_param_names]
                )

            def _logpdf(self, x, *args):
                return self._evaluate("logpdf", x, args)

            def _sf(self, x, *args):
                return self._evaluate("sf", x, args)

            def _isf(self, q, *args):
                return self._evaluate("isf", q, args)

            def _logcdf(self, x, *args):
                return self._evaluate("logcdf", x, args)

            def _logsf(self, x, *args):
                return self._evaluate("logsf", x, args)

            def _entropy(self, *args):
                def evaluate(*shapes):
                    return get_spec(**_zip_param_names(spec_param_names, shapes)).entropy()

                return np.vectorize(evaluate, otypes=[float])(*args) if args else evaluate()

            def _cdf(self, x, *args):
                params = make_params(args)
                x_arr = np.asarray(x)

                if x_arr.shape == () and all(np.asarray(v).shape == () for v in params.values()):
                    return get_spec(**params).cdf(float(x_arr))

                def f(xi, *pi):
                    spec = get_spec(**_zip_param_names(spec_param_names, pi))
                    return spec.cdf(float(xi))

                return np.vectorize(f, otypes=[float])(
                    x_arr, *[np.asarray(params[n]) for n in spec_param_names]
                )

            def _ppf(self, q, *args):
                params = make_params(args)
                q_arr = np.asarray(q)

                if q_arr.shape == () and all(np.asarray(v).shape == () for v in params.values()):
                    return get_spec(**params).ppf(float(q_arr))

                def f(qi, *pi):
                    spec = get_spec(**_zip_param_names(spec_param_names, pi))
                    return spec.ppf(float(qi))

                return np.vectorize(f, otypes=[float])(
                    q_arr, *[np.asarray(params[n]) for n in spec_param_names]
                )

        self._rv = _RV(name=spec_cls.__name__, shapes=shapes)

    def __getattr__(self, item):
        return getattr(self._rv, item)

    @property
    def rv(self):
        return self._rv

    @staticmethod
    def _map_param_name(name: str) -> str:
        # rv_continuous reserves `loc` and `scale` and will generate call
        # signatures that conflict if we use these as shape names.
        if name == "loc":
            return "loc_"
        if name == "scale":
            return "scale_"
        return name

    @classmethod
    def map_params_for_dist(cls, spec_cls, spec_params: dict[str, Any]) -> dict[str, Any]:
        """Map spec parameter names to the shape names used by the rv wrapper."""
        out: dict[str, Any] = {}

        # Determine which parameters are shape parameters
        if hasattr(spec_cls, "scipy_shapes"):
            param_names = tuple(spec_cls.scipy_shapes)
        else:
            param_names = _iter_param_names(spec_cls)

        # Explicitly handle loc and scale if present (unless mapped as shapes)
        has_loc_shape = "loc" in param_names
        has_scale_shape = "scale" in param_names
        if "loc" in spec_params and not has_loc_shape:
            out["loc"] = spec_params["loc"]
        elif "lambda_" in spec_params:
            # Type XII uses lambda_ as location (center)
            out["loc"] = spec_params["lambda_"]

        if "scale" in spec_params and not has_scale_shape:
            out["scale"] = spec_params["scale"]
        elif "theta" in spec_params and "theta" not in param_names:
            out["scale"] = spec_params["theta"]
        elif "beta" in spec_params and "beta" not in param_names:
            out["scale"] = spec_params["beta"]
        elif "sigma" in spec_params and "sigma" not in param_names:
            out["scale"] = spec_params["sigma"]
        elif "b" in spec_params and getattr(spec_cls, "scipy_scale_param", None) == "b":
            out["scale"] = spec_params["b"]
        elif "a" in spec_params and "a" not in param_names:
            # 'a' is usually a shape parameter (Type I bounds it); specs where
            # it acts as the SciPy scale declare that via scipy_scale_param.
            if getattr(spec_cls, "scipy_scale_param", None) == "a":
                out["scale"] = spec_params["a"]

        for name in param_names:
            if name in spec_params:
                out[cls._map_param_name(name)] = spec_params[name]

        # Preserve any extra kwargs (should be rare) without mapping.
        # But do NOT include parameters that are in the spec but excluded from shapes!
        all_spec_params = set(_iter_param_names(spec_cls))

        for k, v in spec_params.items():
            if k not in out and k not in {"loc", "scale"} and k not in param_names:
                # Only pass it if it's NOT a known spec parameter (or if we want to pass it anyway?)
                # If it IS a spec parameter but not in param_names, it means it's excluded (like loc/scale equivalents).
                # We should NOT pass it to rv_continuous as a shape parameter.
                if k not in all_spec_params:
                    out[k] = v
        return out
