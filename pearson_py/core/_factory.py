"""
Core factory module for creating Pearson distributions.
"""

import inspect
import math
from collections.abc import Callable
from enum import Enum
from functools import lru_cache
from typing import Any, Literal, Protocol, TypeAlias, overload, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from ..exceptions import PrecisionError
from ._endpoint import EndpointQuantile, FrozenBetaQuantiles
from ._raw_moments import FrozenMoments

_SPEC_CACHE_SIZE = 128
SpecParams: TypeAlias = dict[str, Any]


class _SpecDelegatingFrozenDistribution:
    """Wrap a frozen SciPy distribution while delegating numeric methods to a spec instance."""

    def __init__(self, dist: Any, spec: Any):
        self._dist = dist
        self._spec = spec
        self.kind = spec.kind
        if self.kind in _BETA_TYPES:
            self.ppf_extended = dist.ppf_extended
            self.isf_extended = dist.isf_extended
            self.cdf_extended = dist.cdf_extended
            self.sf_extended = dist.sf_extended

    def __getattr__(self, item: str) -> Any:
        # copy/pickle probe attributes on an instance whose __dict__ is not
        # populated yet; forwarding those lookups would recurse forever.
        if item in {"_dist", "_spec"}:
            raise AttributeError(item)
        return getattr(self._dist, item)

    def _vectorize_scalar_method(self, name: str):
        if self.kind != PearsonType.IV:
            # Reuse physical-coordinate evaluation for fitted laws too.
            return getattr(self._dist, name)
        scalar = getattr(self._spec, name, None)
        vector = getattr(self._spec, f"{name}_vec", None)

        if not callable(scalar):
            if name == "logpdf":
                return lambda value: np.log(self.pdf(value))
            if name == "sf":
                return lambda value: 1.0 - self.cdf(value)
            if name == "isf":
                return lambda value: self.ppf(1.0 - np.asarray(value, dtype=float))
            raise AttributeError(name)

        scalar_method: Callable[[float], Any] = scalar

        def method(value):
            arr = np.asarray(value, dtype=float)
            if arr.shape == ():
                return scalar_method(float(arr))
            if vector is not None:
                return vector(arr)
            return np.vectorize(lambda item: scalar_method(float(item)), otypes=[float])(arr)

        return method

    def pdf(self, x):
        return self._vectorize_scalar_method("pdf")(x)

    def cdf(self, x):
        return self._vectorize_scalar_method("cdf")(x)

    def ppf(self, q):
        return self._vectorize_scalar_method("ppf")(q)

    def logpdf(self, x):
        return self._vectorize_scalar_method("logpdf")(x)

    def sf(self, x):
        return self._vectorize_scalar_method("sf")(x)

    def isf(self, q):
        return self._vectorize_scalar_method("isf")(q)

    def logcdf(self, x):
        return self._vectorize_scalar_method("logcdf")(x)

    def logsf(self, x):
        return self._vectorize_scalar_method("logsf")(x)

    def median(self):
        return self.ppf(0.5)

    def interval(self, confidence):
        confidence = np.asarray(confidence, dtype=float)
        if np.any((confidence < 0) | (confidence > 1)):
            raise ValueError("confidence must be between zero and one")
        tail = (1 - confidence) / 2
        return self.ppf(tail), self.isf(tail)

    def mean(self):
        return self._spec.mean()

    def var(self):
        return self._spec.var()

    def std(self):
        return np.sqrt(self.var())

    def entropy(self):
        return self._spec.entropy()

    @property
    def random_state(self):
        return self._dist.random_state

    @random_state.setter
    def random_state(self, seed):
        self._dist.random_state = seed

    def rvs(self, size=None, random_state=None):
        if random_state is None:
            random_state = self.random_state
        if self.kind in _BETA_TYPES:
            return self._dist.rvs(size=size, random_state=random_state)
        return self._spec.rvs(size=size, random_state=random_state)

    def moment(self, order, *, strict=False):
        return self._dist.moment(order, strict=strict)

    def moment_exists(self, order, *, strict=False):
        return self._dist.moment_exists(order, strict=strict)

    def moment_existence_limit(self, *, strict=False):
        return self._dist.moment_existence_limit(strict=strict)

    def support(self):
        return self._spec._get_support()

    def stats(self, moments: str = "mv"):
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
    return {name: value for name, value in zip(names, values, strict=True)}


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


_Value: TypeAlias = float | np.floating[Any] | NDArray[np.float64]
_RandomStream: TypeAlias = np.random.Generator | np.random.RandomState


@runtime_checkable
class FrozenPearson(Protocol):
    """Common public interface of a Pearson law with fixed parameters.

    Array-valued parameters can produce arrays even at a scalar argument.
    The statistical summary follows SciPy's excess kurtosis convention.
    """

    @property
    def kind(self) -> PearsonType: ...

    @property
    def random_state(self) -> _RandomStream: ...
    @random_state.setter
    def random_state(self, seed: int | _RandomStream | None) -> None: ...

    def pdf(self, x: ArrayLike, /) -> _Value: ...
    def logpdf(self, x: ArrayLike, /) -> _Value: ...
    def cdf(self, x: ArrayLike, /) -> _Value: ...
    def logcdf(self, x: ArrayLike, /) -> _Value: ...
    def sf(self, x: ArrayLike, /) -> _Value: ...
    def logsf(self, x: ArrayLike, /) -> _Value: ...
    def ppf(self, q: ArrayLike, /) -> _Value: ...
    def isf(self, q: ArrayLike, /) -> _Value: ...
    def support(self) -> tuple[_Value, _Value]: ...
    def mean(self) -> _Value: ...
    def median(self) -> _Value: ...
    def var(self) -> _Value: ...
    def std(self) -> _Value: ...
    def entropy(self) -> _Value: ...
    def moment(self, order: int, /, *, strict: bool = False) -> _Value: ...
    def moment_exists(self, order: int, /, *, strict: bool = False) -> bool | NDArray[np.bool_]: ...
    def moment_existence_limit(self, *, strict: bool = False) -> _Value: ...
    def interval(self, confidence: ArrayLike) -> tuple[_Value, _Value]: ...

    @overload
    def stats(self, moments: Literal["m", "v", "s", "k"]) -> _Value: ...
    @overload
    def stats(self, moments: Literal["mv"] = "mv") -> tuple[_Value, _Value]: ...
    @overload
    def stats(self, moments: Literal["mvsk"]) -> tuple[_Value, _Value, _Value, _Value]: ...
    @overload
    def stats(self, moments: str) -> _Value | tuple[_Value, ...]: ...

    def rvs(
        self,
        size: int | tuple[int, ...] | None = None,
        random_state: int | _RandomStream | None = None,
    ) -> _Value: ...


@runtime_checkable
class BoundedPearson(FrozenPearson, Protocol):
    """Frozen Pearson laws with endpoint-relative quantiles on finite supports."""

    def ppf_extended(self, q: ArrayLike, /) -> EndpointQuantile: ...
    def isf_extended(self, q: ArrayLike, /) -> EndpointQuantile: ...
    def cdf_extended(self, x: EndpointQuantile, /) -> _Value: ...
    def sf_extended(self, x: EndpointQuantile, /) -> _Value: ...


_BETA_TYPES = frozenset(
    {PearsonType.I, PearsonType.II, PearsonType.VIII, PearsonType.IX, PearsonType.XII}
)


def _beta_center(kind, loc):
    # The endpoints alone cannot recover the original center after rounding.
    return loc if kind in (PearsonType.II, PearsonType.VIII, PearsonType.XII) else math.nan


def _beta_geometry(kind, shapes, loc, scale):
    """Normalized beta shapes and separately rounded physical support endpoints."""
    loc, scale = np.asarray(loc, dtype=float), np.asarray(scale, dtype=float)
    params = tuple(np.asarray(v, dtype=float) for v in shapes)
    if kind == PearsonType.I:
        return params[0], params[1], loc, scale, loc + scale
    if kind == PearsonType.IX:
        return 1.0, params[0], loc - scale, scale, loc
    if kind == PearsonType.II:
        scale = scale * params[1]
        a = b = params[0] + 1.0
    elif kind == PearsonType.VIII:
        a = b = params[0]
    else:
        a, b = params
    return a, b, loc - scale, 2 * scale, loc + scale


def _rebuild_generator(spec_cls: Any, random_state: _RandomStream | None = None) -> Any:
    """Recreate the unfrozen generator for ``spec_cls`` (pickle/copy support)."""
    generator = build_generator(spec_cls)
    if random_state is not None:
        generator.random_state = random_state
    return generator


def _validate_param_names(spec_cls: Any, params: SpecParams) -> None:
    """Reject unknown parameter names before applying aliases."""
    known = _iter_param_names(spec_cls)
    unknown = sorted(set(params) - set(known) - {"loc", "scale"})
    if unknown:
        kind = getattr(getattr(spec_cls, "kind", None), "name", spec_cls.__name__)
        raise TypeError(
            f"Unexpected parameter(s) {', '.join(map(repr, unknown))} for Pearson type "
            f"{kind}; valid parameters are {', '.join(map(repr, known))}"
        )


def _real_parameter(name: str, value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"Parameter {name!r} must contain real numbers")
    return array


def _validate_affine_params(dist_params: SpecParams) -> None:
    """Frozen SciPy objects turn a bad loc/scale into NaN results; raise instead."""
    loc = _real_parameter("loc", dist_params.get("loc", 0.0))
    scale = _real_parameter("scale", dist_params.get("scale", 1.0))
    if not np.all(np.isfinite(loc)):
        raise ValueError(f"Parameter 'loc' must be finite, got {loc!r}")
    if not (np.all(np.isfinite(scale)) and np.all(scale > 0)):
        raise ValueError(f"Parameter 'scale' must be finite and positive, got {scale!r}")


def _map_parameters(spec_cls: Any, supplied: SpecParams) -> SpecParams:
    """Resolve the public affine aliases before filling family defaults.

    Type II and X keep their widths in the generator's positional shapes.
    All other family widths map to the generator's outer scale.
    """
    values = supplied.copy()
    _validate_param_names(spec_cls, values)
    aliases = {
        "loc": getattr(spec_cls, "scipy_loc_param", "loc"),
        "scale": getattr(spec_cls, "scipy_scale_param", "scale"),
    }
    for generic, family in aliases.items():
        if generic == family or generic not in values:
            continue
        if family in values:
            # Retain the specific domain error for an invalid affine input.
            _validate_affine_params(values)
            raise ValueError(
                f"Type {spec_cls.kind.name} received both {family!r} and {generic!r}. "
                f"Supply only one name for {generic}."
            )
        values[family] = values.pop(generic)
    for definition in _iter_param_defs(spec_cls):
        if "default" in definition:
            values.setdefault(definition["name"], definition["default"])

    shapes = getattr(spec_cls, "scipy_shapes", _iter_param_names(spec_cls))
    for generic, family in aliases.items():
        if generic != family and family not in shapes:
            values[generic] = values.pop(family)
    return values


def build_generator(spec_cls: Any) -> stats.rv_continuous:
    """Create a SciPy generator with the family's declared shape arguments."""
    shapes = getattr(spec_cls, "scipy_shapes", _iter_param_names(spec_cls))
    return _generator_class(spec_cls)(name=spec_cls.__name__, shapes=", ".join(shapes))


def build_distribution(spec_instance_or_class: Any, **params: Any) -> FrozenPearson:
    """Freeze an explicit family or the spec recovered from supplied moments."""
    if inspect.isclass(spec_instance_or_class):
        spec_cls = spec_instance_or_class
        return build_generator(spec_cls)(**_map_parameters(spec_cls, params))
    if params:
        raise TypeError("Cannot supply additional parameters with a fitted spec")
    return build_from_spec(spec_instance_or_class)


def build_from_spec(
    spec: Any, *, moment_targets: tuple[float, float, float, float] | None = None
) -> FrozenPearson:
    """Keep the input ratios on the frozen law, independent of cached unit shapes."""
    spec_cls = type(spec)
    values = {name: getattr(spec, name) for name in _iter_param_names(spec_cls)}
    frozen = build_generator(spec_cls)(**_map_parameters(spec_cls, values))
    if spec.kind in {PearsonType.IV, PearsonType.V, PearsonType.VI, PearsonType.VII}:
        frozen._pearson_moments.targets = moment_targets
    if isinstance(frozen, _SpecDelegatingFrozenDistribution):
        frozen._spec = spec
        return frozen
    return _attach_spec_instance_methods(frozen, spec)


@lru_cache(maxsize=len(PearsonType))
def _generator_class(spec_cls: Any) -> type[stats.rv_continuous]:
    """Share the adapter class and bounded shape cache, never a generator's RNG."""
    spec_param_names = getattr(spec_cls, "scipy_shapes", _iter_param_names(spec_cls))

    @lru_cache(maxsize=_SPEC_CACHE_SIZE)
    def cached_spec(*values: Any) -> Any:
        return spec_cls(**_zip_param_names(spec_param_names, values))

    def get_spec(*values: Any) -> Any:
        # Zero-dimensional arrays cannot be cache keys. Affine
        # parameters stay outside this cache of unit laws.
        return cached_spec(*(float(v) for v in values))

    class _RV(stats.rv_continuous):
        _spec_cache_info = staticmethod(cached_spec.cache_info)

        def __reduce__(self):
            # The class is created per spec inside this closure, so it
            # cannot be pickled by reference; rebuild it from the
            # importable spec class instead.
            return (_rebuild_generator, (spec_cls, self.random_state))

        def _validate_frozen(self, shapes, loc, scale):
            _validate_affine_params({"loc": loc, "scale": scale})
            for name, value in zip(spec_param_names, shapes, strict=True):
                for item in _real_parameter(name, value).flat:
                    spec_cls._validate_param_values({name: item})
            np.broadcast_shapes(*(np.shape(value) for value in (*shapes, loc, scale)))
            if spec_cls.kind in _BETA_TYPES:
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    _, _, lower, width, upper = _beta_geometry(spec_cls.kind, shapes, loc, scale)
                if not np.all(
                    np.isfinite(width) & np.isfinite(lower) & np.isfinite(upper) & (lower < upper)
                ):
                    raise PrecisionError("Bounded support cannot be resolved in float64")

        def freeze(self, *args, **kwds):
            shapes, loc, scale = self._parse_args(*args, **kwds)
            self._validate_frozen(shapes, loc, scale)
            frozen = super().freeze(*args, **kwds)
            frozen.kind = spec_cls.kind
            # Keep the ordinary SciPy frozen interface and its RNG. Bound
            # methods pickle together and share only this law's own inputs.
            moments = FrozenMoments(frozen.dist, frozen.args, frozen.kwds, frozen.kind.name)
            frozen._pearson_moments = moments
            frozen.moment = moments.moment
            frozen.moment_exists = moments.moment_exists
            frozen.moment_existence_limit = moments.moment_existence_limit
            if frozen.kind in _BETA_TYPES:
                beta = FrozenBetaQuantiles(
                    _beta_geometry(frozen.kind, shapes, loc, scale), _beta_center(frozen.kind, loc)
                )
                frozen.ppf_extended = beta.ppf_extended
                frozen.isf_extended = beta.isf_extended
                frozen.cdf_extended = beta.cdf_extended
                frozen.sf_extended = beta.sf_extended
            if spec_cls.kind == PearsonType.IV:
                if all(np.ndim(value) == 0 for value in (*shapes, loc, scale)):
                    spec = spec_cls(
                        **_zip_param_names(spec_param_names, shapes),
                        loc=float(loc),
                        scale=float(scale),
                    )
                    return _attach_spec_instance_methods(frozen, spec)
            return frozen

        def _beta_parameters(self, args, kwds):
            # These physical-coordinate methods bypass SciPy's default
            # shape mask. In particular m + 1 can be positive for an
            # invalid Type II m. Mask individual invalid inputs.
            shapes, loc, scale = self._parse_args(*args, **kwds)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                a, b, lo, width, hi = _beta_geometry(spec_cls.kind, shapes, loc, scale)
            valid = (
                self._argcheck(*shapes)
                & np.isfinite(width)
                & np.isfinite(lo)
                & np.isfinite(hi)
                & (lo < hi)
                & (np.asarray(scale) > 0)
            )
            return a, b, lo, np.where(valid, width, np.nan), hi, _beta_center(spec_cls.kind, loc)

        def _density(self, x, args, kwds, *, logarithmic):
            if spec_cls.kind in _BETA_TYPES:
                from ..types._beta_numerics import physical_beta_density

                a, b, lo, width, hi, center = self._beta_parameters(args, kwds)
                return physical_beta_density(
                    a, b, x, lo, width, hi, center=center, logarithmic=logarithmic
                )
            if spec_cls.kind in (PearsonType.III, PearsonType.X):
                from ..types.type3_gamma import gamma_density

                (k,), loc, scale = self._parse_args(*args, **kwds)
                if spec_cls.kind == PearsonType.X:
                    k, scale = 1.0, np.asarray(scale) * k
                return gamma_density(x, k, loc, scale, logarithmic=logarithmic)
            if spec_cls.kind == PearsonType.NORMAL:
                with np.errstate(over="ignore", under="ignore"):
                    value = super().logpdf(x, *args, **kwds)
                    return value if logarithmic else np.exp(value)
            if spec_cls.kind == PearsonType.VII:
                from ..types.type7_student_t import student_logpdf

                (nu,), loc, scale = self._parse_args(*args, **kwds)
                value = student_logpdf(x, nu, loc, scale)
                with np.errstate(over="ignore", under="ignore"):
                    return value if logarithmic else np.exp(value)
            if spec_cls.kind in (PearsonType.V, PearsonType.VI, PearsonType.XI):
                from ..types._density import heavy_tail_density

                shapes, loc, scale = self._parse_args(*args, **kwds)
                return heavy_tail_density(
                    x,
                    shapes,
                    loc,
                    scale,
                    inverse=spec_cls.kind == PearsonType.V,
                    lomax=spec_cls.kind == PearsonType.XI,
                    logarithmic=logarithmic,
                )
            method = super().logpdf if logarithmic else super().pdf
            return method(x, *args, **kwds)

        def pdf(self, x, *args, **kwds):
            return self._density(x, args, kwds, logarithmic=False)

        def logpdf(self, x, *args, **kwds):
            return self._density(x, args, kwds, logarithmic=True)

        def _physical_beta(self, x, args, kwds, *, survival=False, logarithmic=False):
            # Work in physical support coordinates: subtracting loc and then
            # adding a half-width can erase representable endpoint increments.
            from ..types._beta_numerics import physical_beta_probabilities

            a, b, lo, width, hi, center = self._beta_parameters(args, kwds)
            return physical_beta_probabilities(
                a, b, x, lo, width, hi, center=center, survival=survival, logarithmic=logarithmic
            )

        def _probability(self, x, args, kwds, *, survival, logarithmic):
            kind = spec_cls.kind
            if kind in _BETA_TYPES:
                return self._physical_beta(
                    x, args, kwds, survival=survival, logarithmic=logarithmic
                )
            if kind in (PearsonType.VII, PearsonType.XI):
                from ..types._log_tails import lomax_tail, student_tail

                (shape,), loc, scale = self._parse_args(*args, **kwds)
                tail = student_tail if kind == PearsonType.VII else lomax_tail
                return tail(x, shape, loc, scale, survival=survival, logarithmic=logarithmic)
            if kind in (PearsonType.III, PearsonType.V, PearsonType.VI, PearsonType.X):
                from ..types._log_tails import one_sided_log_tail
                from ..types.type3_gamma import gamma_probability

                shapes, loc, scale = self._parse_args(*args, **kwds)
                if kind == PearsonType.X:
                    # The exponential stores theta as a shape.
                    scale = np.asarray(scale) * shapes[0]
                    shapes = (1.0,)
                if not logarithmic and kind in (PearsonType.III, PearsonType.X):
                    if kind == PearsonType.III and np.ndim(scale) == 0 and scale == 1:
                        # Keep the cached unit specs for repeated shape calls.
                        method = super().sf if survival else super().cdf
                        return method(x, *args, **kwds)
                    return gamma_probability(x, shapes[0], loc, scale, survival=survival)
                value = one_sided_log_tail(
                    x, shapes, loc, scale, survival=survival, inverse=kind == PearsonType.V
                )
                with np.errstate(under="ignore"):
                    return value if logarithmic else np.exp(value)
            if kind == PearsonType.NORMAL:
                # The direct normal CDF rounds to zero around -38 even
                # though a subnormal probability can still be represented.
                method = super().logsf if survival else super().logcdf
                with np.errstate(over="ignore", under="ignore"):
                    value = method(x, *args, **kwds)
                    return value if logarithmic else np.exp(value)
            if logarithmic:
                method = super().logsf if survival else super().logcdf
            else:
                method = super().sf if survival else super().cdf
            return method(x, *args, **kwds)

        def cdf(self, x, *args, **kwds):
            return self._probability(x, args, kwds, survival=False, logarithmic=False)

        def sf(self, x, *args, **kwds):
            return self._probability(x, args, kwds, survival=True, logarithmic=False)

        def logcdf(self, x, *args, **kwds):
            return self._probability(x, args, kwds, survival=False, logarithmic=True)

        def logsf(self, x, *args, **kwds):
            return self._probability(x, args, kwds, survival=True, logarithmic=True)

        def _public_quantile(self, q, args, kwds, *, survival=False):
            if spec_cls.kind in (PearsonType.III, PearsonType.V):
                from ..types._tail_quantiles import gamma_quantile

                (k,), loc, scale = self._parse_args(*args, **kwds)
                return gamma_quantile(
                    q, k, loc, scale, survival=survival, inverse=spec_cls.kind == PearsonType.V
                )
            if spec_cls.kind in (PearsonType.VI, PearsonType.VII):
                from ..types._tail_quantiles import beta_prime_quantile, student_quantile

                shapes, loc, scale = self._parse_args(*args, **kwds)
                if spec_cls.kind == PearsonType.VII:
                    return student_quantile(q, shapes[0], loc, scale, survival=survival)
                return beta_prime_quantile(q, shapes[0], shapes[1], loc, scale, survival=survival)
            if spec_cls.kind not in _BETA_TYPES:
                function = super().isf if survival else super().ppf
                return function(q, *args, **kwds)
            from ..types._beta_numerics import physical_beta_quantile

            a, b, lo, width, hi, center = self._beta_parameters(args, kwds)
            return physical_beta_quantile(a, b, q, lo, width, hi, center=center, survival=survival)

        def rvs(self, *args, **kwds):
            if spec_cls.kind not in _BETA_TYPES:
                return super().rvs(*args, **kwds)
            # Keep SciPy's size, broadcasting and random-state semantics,
            # but apply the inverse on the final support before rounding.
            random_state = kwds.pop("random_state", None)
            shapes, loc, scale, size = self._parse_args_rvs(*args, **kwds)
            self._validate_frozen(shapes, loc, scale)
            uniforms = stats.uniform.rvs(
                size=size,
                random_state=(self.random_state if random_state is None else random_state),
            )
            return self.ppf(uniforms, *shapes, loc=loc, scale=scale)

        def ppf(self, q, *args, **kwds):
            return self._public_quantile(q, args, kwds)

        def isf(self, q, *args, **kwds):
            return self._public_quantile(q, args, kwds, survival=True)

        def _get_support(self, *args):
            def limits(*values):
                return get_spec(*values)._get_support()

            if all(np.ndim(v) == 0 for v in args):
                return limits(*args)
            return np.vectorize(limits, otypes=[float, float])(*args)

        def _argcheck(self, *args):
            if not args:
                return True

            def check(*values: Any) -> bool:
                return spec_cls._check_param_values(**_zip_param_names(spec_param_names, values))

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
            return self._physical_moment(order, args, kwds)

        def _physical_moment(self, order, args, kwds, *, reflect_about=None):
            from ._raw_moments import moment_order, raw_moment

            n = moment_order(order)
            shapes, loc, scale = self._parse_args(*args, **kwds)

            def evaluate(location, factor, *params):
                if not (
                    factor > 0 and np.isfinite([location, factor]).all() and self._argcheck(*params)
                ):
                    return math.nan
                return raw_moment(
                    spec_cls.kind.name, params, location, factor, n, reflect_about=reflect_about
                )

            return np.vectorize(evaluate, otypes=[float])(loc, scale, *shapes)[()]

        def _stats(self, *args, **kwds):
            def summary(*values):
                spec = get_spec(*values)
                return spec.mean(), spec.var(), spec.skew(), spec.kurt() - 3.0

            if all(np.ndim(v) == 0 for v in args):
                return summary(*args)
            return np.vectorize(summary, otypes=[float] * 4)(*args)

        def _pdf(self, x, *args):
            return self._evaluate("pdf", x, args)

        def _cdf(self, x, *args):
            return self._evaluate("cdf", x, args)

        def _ppf(self, q, *args):
            return self._evaluate("ppf", q, args)

        def _evaluate(self, method, x, args):
            def evaluate(value, *shapes):
                spec = get_spec(*shapes)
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

            if np.ndim(x) == 0 and all(np.ndim(v) == 0 for v in args):
                return evaluate(x, *args)
            # SciPy may expand a single shape into a repeated array when
            # masking inputs. A single spec can then evaluate the whole batch.
            # Genuinely varying shapes still require per-element dispatch.
            if np.size(x) and hasattr(spec_cls, f"{method}_vec"):
                shapes = tuple(np.asarray(v) for v in args)
                if all(v.size and (v.size == 1 or np.all(v == v.flat[0])) for v in shapes):
                    spec = get_spec(*(v.flat[0] for v in shapes))
                    return getattr(spec, f"{method}_vec")(x)
            return np.vectorize(evaluate, otypes=[float])(x, *args)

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
                return get_spec(*shapes).entropy()

            return np.vectorize(evaluate, otypes=[float])(*args) if args else evaluate()

    return _RV
