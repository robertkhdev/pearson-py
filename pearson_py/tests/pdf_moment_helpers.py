"""Shared numerical PDF moment recovery helpers for Pearson validation tests."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import IntegrationWarning, quad
from scipy.special import roots_jacobi

MASS_ATOL = 1e-6
MEAN_ATOL = 1e-6
VAR_ATOL = 1e-5
SKEW_ATOL = 1e-4
KURT_ATOL = 1e-3

PDF_MOMENT_TOLERANCES = {
    "mass": MASS_ATOL,
    "mean": MEAN_ATOL,
    "var": VAR_ATOL,
    "skew": SKEW_ATOL,
    "kurt": KURT_ATOL,
}

SPEC_NAME_TO_KIND = {
    "Type0NormalSpec": "NORMAL",
    "Type1BetaSpec": "I",
    "Type2SymmetricBetaSpec": "II",
    "Type3GammaSpec": "III",
    "Type4Spec": "IV",
    "Type5Spec": "V",
    "Type6Spec": "VI",
    "Type7StudentTSpec": "VII",
    "Type8Spec": "VIII",
    "Type9Spec": "IX",
    "Type10Spec": "X",
    "Type11Spec": "XI",
    "Type12Spec": "XII",
}


@dataclass(frozen=True)
class PDFMomentToleranceProfile:
    """Metadata describing how a PDF moment check should be interpreted."""

    pearson_type: str
    support_category: str
    tail_severity: str
    endpoint_singularity: str
    tolerances: dict[str, float]


def _kind_name(dist) -> str:
    kind = getattr(dist, "kind", None)
    if kind is None:
        spec_cls = _dist_spec_cls(dist)
        kind = getattr(spec_cls, "kind", None)
    name = str(getattr(kind, "name", kind))
    if name != "None":
        return name
    return SPEC_NAME_TO_KIND.get(_dist_spec_name(dist), name)


def _dist_spec_cls(dist):
    spec = getattr(dist, "_spec", None)
    if spec is not None:
        return spec.__class__
    rv = getattr(dist, "dist", None)
    return getattr(rv, "_spec_cls", None)


def _dist_spec_name(dist) -> str:
    spec_cls = _dist_spec_cls(dist)
    if spec_cls is not None:
        return getattr(spec_cls, "__name__", "")
    rv = getattr(dist, "dist", None)
    return str(getattr(rv, "name", ""))


def _support_category(lower: float, upper: float) -> str:
    if np.isfinite(lower) and np.isfinite(upper):
        return "finite"
    if np.isfinite(lower):
        return "lower_finite"
    if np.isfinite(upper):
        return "upper_finite"
    return "unbounded"


def pearson_stats(dist, *, moments: str = "mvsk"):
    """Convert public SciPy excess kurtosis to Pearson kurtosis once.

    Production ``stats`` follows SciPy; PDF integrations
    express the fourth standardized moment (beta2). Keep conversion explicit
    at the validation boundary, never in the public API.
    """
    values = dist.stats(moments=moments)
    if len(moments) == 1:
        return values + 3.0 if moments == "k" else values
    return tuple(
        value + 3.0 if key == "k" else value for key, value in zip(moments, values, strict=True)
    )


def _tail_severity(dist, support_category: str) -> str:
    try:
        _, _, _, kurt = pearson_stats(dist)
    except Exception:
        return "unknown"
    if not np.isfinite(kurt):
        return "infinite_moment"
    if support_category != "finite" and kurt >= 20.0:
        return "heavy"
    if support_category != "finite" and kurt >= 8.0:
        return "moderate"
    return "regular"


def _endpoint_singularity(dist) -> str:
    beta_params = beta_like_params(dist)
    if beta_params is None:
        return "none"
    alpha_shape, beta_shape, _, _ = beta_params
    if alpha_shape < 1.0 and beta_shape < 1.0:
        return "both"
    if alpha_shape < 1.0:
        return "lower"
    if beta_shape < 1.0:
        return "upper"
    return "none"


def pdf_moment_tolerance_profile(dist) -> PDFMomentToleranceProfile:
    """Return family-aware metadata without relaxing the active tolerances."""
    lower, upper = dist.support()
    support_category = _support_category(float(lower), float(upper))
    return PDFMomentToleranceProfile(
        pearson_type=_kind_name(dist),
        support_category=support_category,
        tail_severity=_tail_severity(dist, support_category),
        endpoint_singularity=_endpoint_singularity(dist),
        tolerances=dict(PDF_MOMENT_TOLERANCES),
    )


@cache
def _legendre_rule(n: int = 500) -> tuple[np.ndarray, np.ndarray]:
    return leggauss(n)


@cache
def _jacobi_rule(n: int, alpha: float, beta: float) -> tuple[np.ndarray, np.ndarray]:
    return roots_jacobi(n, alpha, beta)


def beta_like_params(dist) -> tuple[float, float, float, float] | None:
    """Return beta-shape and support parameters for bounded beta-family specs."""
    spec = getattr(dist, "_spec", None)
    kind = _kind_name(dist)
    kwds = getattr(dist, "kwds", {})

    if spec is None:
        spec_name = _dist_spec_name(dist)
        args = tuple(getattr(dist, "args", ()))
        lower, upper = dist.support()
        scale = float(upper - lower) if np.isfinite(lower) and np.isfinite(upper) else None

        def parameter(index, name):
            return args[index] if len(args) > index else kwds.get(name)

        if scale is not None:
            if spec_name == "Type1BetaSpec" and parameter(0, "a") is not None:
                return float(parameter(0, "a")), float(parameter(1, "b")), float(lower), scale
            if spec_name == "Type2SymmetricBetaSpec" and parameter(0, "m") is not None:
                shape = float(parameter(0, "m")) + 1.0
                return shape, shape, float(lower), scale
            if spec_name == "Type8Spec" and parameter(0, "m") is not None:
                shape = float(parameter(0, "m"))
                return shape, shape, float(lower), scale
            if spec_name == "Type9Spec" and parameter(0, "m") is not None:
                return 1.0, float(parameter(0, "m")), float(lower), scale
            if spec_name == "Type12Spec" and parameter(0, "m") is not None:
                return float(parameter(0, "m")), float(parameter(1, "n")), float(lower), scale
        if kind == "VIII" and "m" in kwds:
            return float(kwds["m"]), float(kwds["m"]), float(lower), float(upper - lower)
        return None
    if (
        hasattr(spec, "a")
        and hasattr(spec, "b")
        and hasattr(spec, "loc")
        and hasattr(spec, "scale")
    ):
        return float(spec.a), float(spec.b), float(spec.loc), float(spec.scale)
    if kind == "VIII" and hasattr(spec, "m") and hasattr(spec, "a"):
        half_width = float(spec.a)
        return float(spec.m), float(spec.m), -half_width, 2.0 * half_width
    if kind == "XII" and hasattr(spec, "m") and hasattr(spec, "n"):
        sigma = float(spec.sigma)
        return float(spec.m), float(spec.n), float(spec.lambda_ - sigma), 2.0 * sigma
    return None


def beta_prime_params(dist) -> tuple[float, float, float, float] | None:
    """Return beta-prime shape and support parameters for Type VI specs."""
    spec = getattr(dist, "_spec", None)
    kind = _kind_name(dist)
    kwds = getattr(dist, "kwds", {})

    if spec is None:
        spec_name = _dist_spec_name(dist)
        args = tuple(getattr(dist, "args", ()))
        lower, _ = dist.support()
        if spec_name == "Type6Spec" and (len(args) >= 2 or {"m", "n"} <= kwds.keys()):
            return (
                float(args[0] if args else kwds["m"]),
                float(args[1] if args else kwds["n"]),
                float(lower),
                float(kwds.get("scale", 1.0)),
            )
        if kind == "VI" and len(args) >= 2:
            return (
                float(args[0]),
                float(args[1]),
                float(lower),
                float(kwds.get("scale", 1.0)),
            )
        return None

    if kind == "VI" and all(hasattr(spec, name) for name in ("m", "n", "loc", "theta")):
        return float(spec.m), float(spec.n), float(spec.loc), float(spec.theta)
    return None


def weighted_beta_pdf_moments(dist, n: int = 64) -> tuple[float, float, float, float, float]:
    """Integrate beta-like PDFs with Gauss-Jacobi weights for endpoint singularities."""
    alpha_shape, beta_shape, loc, scale = beta_like_params(dist)
    z, weights = _jacobi_rule(n, beta_shape - 1.0, alpha_shape - 1.0)
    t = 0.5 * (z + 1.0)
    x = loc + scale * t

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        jacobi_weight = (1.0 - z) ** (beta_shape - 1.0) * (1.0 + z) ** (alpha_shape - 1.0)
        base = dist.pdf(x) * scale / (2.0 * jacobi_weight)

    return moments_from_weighted_grid(x, weights * base)


def _central_from_standardized_integrals(values, center, scale):
    """Recover physical central moments without large physical raw powers."""
    mass, first, second, third, fourth = map(float, values)
    if not np.all(np.isfinite(values)) or mass <= 0:
        raise ValueError("PDF moment integration returned nonfinite values or nonpositive mass")
    first, second, third, fourth = (value / mass for value in (first, second, third, fourth))
    variance = second - first**2
    if variance <= 0 or not np.isfinite(variance):
        raise ValueError("PDF moment integration returned invalid variance")
    skew = (third - 3 * first * second + 2 * first**3) / variance**1.5
    kurt = (fourth - 4 * first * third + 6 * first**2 * second - 3 * first**4) / variance**2
    return mass, center + scale * first, scale**2 * variance, skew, kurt


def weighted_beta_prime_pdf_moments(dist, n: int = 64) -> tuple[float, float, float, float, float]:
    """Integrate each Type VI moment with its own tail-matched Jacobi rule.

    Under t=(x-loc)/(scale+x-loc), the kth moment has endpoint weight
    (1-t)**(beta-k-1). Moving this factor into the quadrature weight removes
    the near-divergent fourth-moment singularity instead of increasing a
    fixed rule or relaxing the accuracy requirement. Values come from the
    public density; no analytic moment is substituted for an integral.
    """
    alpha_shape, beta_shape, loc, physical_scale = beta_prime_params(dist)
    if beta_shape <= 4:
        raise ValueError("PDF fourth-moment recovery requires beta-prime tail shape > 4")
    center, variance = dist.stats(moments="mv")
    scale = float(np.sqrt(variance))
    values = []
    for order in range(5):
        z, weights = _jacobi_rule(n, beta_shape - order - 1.0, alpha_shape - 1.0)
        t = 0.5 * (z + 1.0)
        one_minus_t = 1.0 - t
        x = loc + physical_scale * t / one_minus_t
        log_weight = (beta_shape - order - 1.0) * np.log1p(-z) + (alpha_shape - 1.0) * np.log1p(z)
        log_dx = np.log(physical_scale / 2.0) - 2 * np.log(one_minus_t)
        ratio = np.exp(dist.logpdf(x) + log_dx - log_weight)
        standardized = (x - center) / scale
        values.append(float(np.sum(weights * ratio * standardized**order)))
    return _central_from_standardized_integrals(values, center, scale)


def adaptive_pdf_moments(dist) -> tuple[float, float, float, float, float]:
    """Independently integrate the physical density in standardized coordinates.

    This uses QUADPACK on physical x=center+scale*z. It does not call the
    production Type IV asinh-coordinate kernel, normalizer, CDF or PPF.
    A declared mean/variance only conditions coordinates; density integrals
    determine all recovered moments and expose incorrect declared values.
    """
    center, variance = dist.stats(moments="mv")
    center, scale = float(center), float(np.sqrt(variance))
    if not np.isfinite(center) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Physical PDF integration requires finite mean and positive variance")
    lower, upper = dist.support()
    lower, upper = (lower - center) / scale, (upper - center) / scale
    values = []
    for order in range(5):

        def integrand(z, order=order):
            return z**order * dist.pdf(center + scale * z) * scale

        with warnings.catch_warnings():
            warnings.simplefilter("error", IntegrationWarning)
            value, error = quad(integrand, lower, upper, epsabs=2e-10, epsrel=2e-10, limit=400)
        if not np.isfinite(value) or not np.isfinite(error) or error > 2e-7 * max(1.0, abs(value)):
            raise ValueError(
                f"Independent PDF quadrature failed to resolve moment {order}: {error}"
            )
        values.append(value)
    return _central_from_standardized_integrals(values, center, scale)


def general_pdf_moments(dist, n: int = 500) -> tuple[float, float, float, float, float]:
    """Integrate non-beta PDFs on their support using a finite Gauss-Legendre transform."""
    u, weights = _legendre_rule(n)
    lower, upper = dist.support()

    if np.isfinite(lower) and np.isfinite(upper):
        half_width = 0.5 * (upper - lower)
        x = 0.5 * (lower + upper) + half_width * u
        transformed_weights = half_width * weights
        return moments_from_weighted_grid(x, transformed_weights * dist.pdf(x))

    original = _infinite_support_pdf_moments(
        dist,
        lower,
        upper,
        u,
        weights,
        center=0.0,
        scale=1.0,
    )
    original_mass_error = abs(original[0] - 1.0)
    if original_mass_error <= MASS_ATOL:
        return original

    center, scale = _integration_center_scale(dist, lower, upper)
    try:
        adaptive = _infinite_support_pdf_moments(
            dist,
            lower,
            upper,
            u,
            weights,
            center=center,
            scale=scale,
        )
    except Exception:
        return original

    adaptive_mass_error = abs(adaptive[0] - 1.0)
    if np.isfinite(adaptive_mass_error) and adaptive_mass_error < original_mass_error:
        return adaptive
    return original


def _infinite_support_pdf_moments(
    dist,
    lower: float,
    upper: float,
    u: np.ndarray,
    weights: np.ndarray,
    *,
    center: float,
    scale: float,
) -> tuple[float, float, float, float, float]:
    t = 0.5 * (u + 1.0)
    transformed_weights = 0.5 * weights
    if np.isfinite(lower) and np.isposinf(upper):
        one_minus_t = 1.0 - t
        x = lower + scale * t / one_minus_t
        transformed_weights = transformed_weights * scale / one_minus_t**2
    elif np.isneginf(lower) and np.isfinite(upper):
        one_minus_t = 1.0 - t
        x = upper - scale * t / one_minus_t
        transformed_weights = transformed_weights * scale / one_minus_t**2
    else:
        y = np.tan(np.pi * (t - 0.5))
        x = center + scale * y
        transformed_weights = transformed_weights * scale * np.pi * (1.0 + y**2)

    return moments_from_weighted_grid(x, transformed_weights * dist.pdf(x))


def _finite_positive(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if np.isfinite(number) and number > 0.0:
        return number
    return None


def _finite_number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if np.isfinite(number):
        return number
    return None


def _safe_ppf(dist, q: float) -> float | None:
    try:
        return _finite_number(dist.ppf(q))
    except Exception:
        return None


def _safe_stats_center_scale(dist) -> tuple[float | None, float | None]:
    try:
        mean, var = dist.stats(moments="mv")
    except Exception:
        return None, None
    center = _finite_number(mean)
    variance = _finite_positive(var)
    scale = float(np.sqrt(variance)) if variance is not None else None
    return center, scale


def _integration_center_scale(dist, lower: float, upper: float) -> tuple[float, float]:
    """Choose a numerically useful location/scale for infinite-support transforms."""
    stats_center, stats_scale = _safe_stats_center_scale(dist)
    q25 = _safe_ppf(dist, 0.25)
    q50 = _safe_ppf(dist, 0.50)
    q75 = _safe_ppf(dist, 0.75)

    center = q50 if q50 is not None else stats_center
    if center is None:
        center = 0.0

    scale_candidates: list[float] = []
    if stats_scale is not None:
        scale_candidates.append(stats_scale)
    if q25 is not None and q75 is not None and q75 > q25:
        scale_candidates.append(0.5 * (q75 - q25))
    if np.isfinite(lower) and q75 is not None:
        scale_candidates.append(q75 - lower)
    if np.isfinite(upper) and q25 is not None:
        scale_candidates.append(upper - q25)

    scale = next((candidate for candidate in scale_candidates if candidate > 0.0), 1.0)
    return center, scale


def moments_from_weighted_grid(
    x: np.ndarray,
    weighted_pdf: np.ndarray,
) -> tuple[float, float, float, float, float]:
    mass = float(np.sum(weighted_pdf))
    mean = float(np.sum(weighted_pdf * x) / mass)
    centered = x - mean
    var = float(np.sum(weighted_pdf * centered**2) / mass)
    std = np.sqrt(var)
    z = centered / std
    skew = float(np.sum(weighted_pdf * z**3) / mass)
    kurt = float(np.sum(weighted_pdf * z**4) / mass)
    return mass, mean, var, skew, kurt


def numerical_pdf_moments(dist) -> tuple[float, float, float, float, float]:
    if beta_like_params(dist) is not None:
        return weighted_beta_pdf_moments(dist)
    if beta_prime_params(dist) is not None:
        return weighted_beta_prime_pdf_moments(dist)
    if _kind_name(dist) in {"IV", "VII"}:
        return adaptive_pdf_moments(dist)
    return general_pdf_moments(dist)
