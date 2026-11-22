"""Independent public-contract regressions from the prepublication audit."""

import numpy as np
import pytest
from scipy import stats

from pearson_py import MomentDomainError, PearsonType, fit, from_moments, get_dist
from pearson_py.distributions import Normal, TypeII, TypeIV

pytestmark = [pytest.mark.core, pytest.mark.numerical, pytest.mark.protocol]


@pytest.mark.parametrize("construct", [lambda: from_moments(0, 1, 0, 3), lambda: Normal()])
def test_scipy_statistics_and_raw_fourth_moment(construct):
    law = construct()
    assert law.stats(moments="k") == pytest.approx(0)
    assert law.moment(4) == pytest.approx(3)


def test_shifted_scaled_raw_fourth_moment():
    law = from_moments(2, 4, 0, 3)
    assert law.moment(4) == pytest.approx(160)


@pytest.mark.parametrize(
    "reference",
    [
        stats.gamma(4, loc=-2, scale=1.5),
        stats.expon(loc=1, scale=2),
        stats.invgamma(9, loc=1, scale=2),
        stats.betaprime(3, 8, loc=1, scale=2),
    ],
)
def test_reflected_moment_families(reference):
    mean, var, skew, excess = reference.stats(moments="mvsk")
    law = from_moments(mean, var, -skew, excess + 3)
    assert law.stats(moments="mvsk") == pytest.approx((mean, var, -skew, excess))
    q = np.array([0.01, 0.2, 0.5, 0.9, 0.99])
    x = mean + (mean - reference.isf(q))
    np.testing.assert_allclose(law.ppf(q), x, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(law.cdf(x), q, atol=1e-10)
    np.testing.assert_allclose(law.sf(x), 1 - q, atol=1e-10)
    np.testing.assert_allclose(law.pdf(x), reference.pdf(mean + (mean - x)), rtol=1e-9)
    lower, upper = reference.support()
    np.testing.assert_allclose(law.support(), (mean + (mean - upper), mean + (mean - lower)))
    assert law.entropy() == pytest.approx(reference.entropy(), abs=1e-9)
    samples = law.rvs(size=(3, 4), random_state=42)
    assert samples.shape == (3, 4)
    np.testing.assert_array_equal(samples, law.rvs(size=(3, 4), random_state=42))
    assert law.moment(4) == pytest.approx(
        mean**4 + 6 * mean**2 * var - 4 * mean * skew * var**1.5 + (excess + 3) * var**2
    )


def test_type_xi_public_scale_parameter():
    law = get_dist(PearsonType.XI, m=5, b=7, loc=3)
    reference = stats.lomax(5, scale=7, loc=3)
    assert law.mean() == pytest.approx(reference.mean())
    np.testing.assert_allclose(law.cdf([3, 5, 10]), reference.cdf([3, 5, 10]))


@pytest.mark.parametrize("kurt", [2.99999, 2.9999995, 2.99999998])
def test_near_normal_type_ii_recovers_target(kurt):
    law = from_moments(0, 1, 0, kurt)
    assert law.stats(moments="k") + 3 == pytest.approx(kurt, abs=1e-12)
    assert law.var() == pytest.approx(1)


def test_small_nonzero_skew_constructs_consistently():
    law = from_moments(0, 1, 1e-5, 2.5)
    assert law.stats(moments="s") == pytest.approx(1e-5, abs=1e-8)


@pytest.mark.parametrize("law", [get_dist(PearsonType.II, m=2.5, a=3), TypeII(2.5, 3)])
def test_type_ii_has_one_frozen_protocol(law):
    assert law.support() == (-3, 3)
    assert law.pdf(0) > 0
    assert law.cdf(0) == pytest.approx(0.5)
    assert law.ppf(0.5) == pytest.approx(0, abs=1e-12)
    assert len(law.stats(moments="mvsk")) == 4
    assert law.rvs(size=2, random_state=0).shape == (2,)


@pytest.mark.parametrize(
    "law", [from_moments(0, 1, 0, 3), get_dist(PearsonType.NORMAL, loc=0, scale=1), Normal()]
)
def test_public_normal_direct_tails(law):
    assert law.logpdf(100) == pytest.approx(stats.norm.logpdf(100))
    assert law.sf(10) == pytest.approx(stats.norm.sf(10), rel=1e-12, abs=0)
    assert law.isf(1e-20) == pytest.approx(stats.norm.isf(1e-20))
    assert law.logcdf(-100) == pytest.approx(stats.norm.logcdf(-100))
    assert law.logsf(100) == pytest.approx(stats.norm.logsf(100))


def test_explicit_type_iv_keeps_direct_tail():
    law = TypeIV(4, 2)
    assert law.sf(law.isf(1e-20)) == pytest.approx(1e-20, rel=1e-9, abs=0)


@pytest.mark.parametrize("nu", [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5])
def test_student_moment_existence_matches_scipy(nu):
    law = get_dist(PearsonType.VII, nu=nu, loc=1, scale=2)
    np.testing.assert_allclose(
        law.stats(moments="mvsk"), stats.t(nu, loc=1, scale=2).stats(moments="mvsk"), equal_nan=True
    )


@pytest.mark.parametrize(
    "construct",
    [
        lambda: get_dist(PearsonType.IV, m=4, nu=1e200, scale=1e-200),
        lambda: TypeIV(4, 1e200, scale=1e-200),
    ],
)
def test_public_type_iv_keeps_finite_physical_moments(construct):
    law = construct()
    assert law.mean() == pytest.approx(-1 / 6)
    assert law.var() == pytest.approx(1 / 180)
    assert law.stats(moments="mvsk") == pytest.approx((-1 / 6, 1 / 180, -np.sqrt(5), 12))
    assert np.isfinite(law.logcdf(-1e100))


@pytest.mark.parametrize("q", [1e-20, 1e-100, 1e-300])
def test_public_bounded_tail_uses_upper_distance(q):
    law = get_dist(PearsonType.XII, m=1, n=1, lambda_=-0.5, sigma=0.5)
    assert law.sf(-q) == pytest.approx(q, rel=1e-12, abs=0)
    assert law.isf(q) == pytest.approx(-q, rel=1e-12, abs=0)


def test_reflected_interval_and_statistics_follow_frozen_array_semantics():
    law = from_moments(2, 1, -1, 4.5)
    confidence = np.array([0.5, 0.9])
    lower, upper = law.interval(confidence)
    np.testing.assert_allclose(law.cdf(lower), (1 - confidence) / 2)
    np.testing.assert_allclose(law.sf(upper), (1 - confidence) / 2)
    assert law.stats(moments="vm") == pytest.approx((2, 1))
    assert law.stats(moments="ss") == pytest.approx(-1)


def test_reflected_inverse_gamma_divergent_higher_moments():
    reference = stats.invgamma(4.5)
    mean, var, skew, excess = reference.stats(moments="mvsk")
    law = from_moments(mean, var, -skew, excess + 3)
    assert law.moment(5) == -np.inf
    assert law.moment(6) == np.inf


# --- Release-review regressions -------------------------------------------


@pytest.mark.parametrize(
    "moments",
    [
        (1e5, 1e-4, 0.5, 4.0),  # Type IV
        (1e6, 1e-4, 0.5, 4.0),
        (1e7, 1e-4, 0.5, 4.0),
        (1e8, 1.0, 0.5, 4.0),
        (-1e8, 1.0, -0.5, 4.0),
        (1e8, 1.0, 1.0, 4.6),  # Type VI
        (1e8, 1.0, -1.0, 4.6),
        (-1e8, 1e-4, 1.0, 4.6),
    ],
)
def test_moment_construction_is_location_invariant(moments):
    """A large mean must not perturb the shape recovered from central moments."""
    mean, var, skew, kurt = moments
    shifted = from_moments(mean, var, skew, kurt)
    centered = from_moments(0.0, var, skew, kurt)
    assert shifted.kind == centered.kind
    got = np.array([float(v) for v in shifted.stats(moments="mvsk")])
    np.testing.assert_allclose(got[0], mean, rtol=1e-15)
    np.testing.assert_allclose(got[1:], [var, skew, kurt - 3], rtol=1e-12)
    # Same law up to translation, checked at offsets exactly representable
    # near the large mean.
    offsets = np.array([-1.0, -0.25, 0.5, 2.0]) * np.sqrt(var)
    points = mean + offsets
    # The location itself is only representable to one float spacing at
    # ``mean``; allow that much relative to the standard deviation.
    resolution = max(1e-9, 8 * np.spacing(abs(mean)) / np.sqrt(var))
    np.testing.assert_allclose(shifted.cdf(points), centered.cdf(points - mean), rtol=resolution)


def test_type_xii_moment_construction_is_location_invariant():
    from pearson_py.types.type12_betalogistic import Type12Spec

    centered = Type12Spec.from_moments(0.0, 1.0, 0.3, 2.5)
    shifted = Type12Spec.from_moments(1e8, 1.0, 0.3, 2.5)
    assert (shifted.m, shifted.n, shifted.sigma) == pytest.approx(
        (centered.m, centered.n, centered.sigma), rel=1e-12
    )
    assert shifted.lambda_ - 1e8 == pytest.approx(centered.lambda_, abs=1e-7)


_COPY_CASES = [
    (0, 1, 0, 3),
    (0, 1, 0, 2.5),
    (0, 1, 0, 1.6),
    (0, 1, 0, 4.5),
    (2, 3, 0.5, 4),
    (1, 2, 0.8, 3.2),
    (0, 1, 2, 9),
    (0, 1, -2, 9),
    (0, 1, 1, 4.5),
    (0, 1, -1, 4.6),
]


@pytest.mark.parametrize("moments", _COPY_CASES)
def test_distributions_survive_pickle_and_copy(moments):
    import copy
    import pickle

    law = from_moments(*moments)
    x = law.ppf(0.3)
    for clone in (pickle.loads(pickle.dumps(law)), copy.deepcopy(law), copy.copy(law)):
        assert clone.kind == law.kind
        assert clone.support() == law.support()
        assert clone.cdf(x) == law.cdf(x)
        assert clone.pdf(x) == law.pdf(x)
        np.testing.assert_array_equal(
            clone.rvs(size=3, random_state=7), law.rvs(size=3, random_state=7)
        )


def test_unfrozen_generators_survive_pickle():
    import pickle

    clone = pickle.loads(pickle.dumps(TypeIV))
    assert clone(m=3.0, nu=1.0).cdf(0.2) == TypeIV(m=3.0, nu=1.0).cdf(0.2)


def test_coefficient_converters_return_independent_dicts():
    from pearson_py.core._moments import pearson_coefficients_from_variance as canonical
    from pearson_py.param_conversion import pearson_coefficients_from_stddev as wrapper

    for convert, args in ((canonical, (0.0, 1.0, 0.5, 4.0)), (wrapper, (0.0, 1.0, 0.5, 4.0))):
        first = convert(*args)
        expected = dict(first)
        first["a1"] = 999.0
        first.clear()
        assert convert(*args) == expected


def test_bounds_confirm_but_cannot_change_the_support():
    moments = (0.5, 0.05, 0.2, 2.2)
    lower, upper = (float(v) for v in from_moments(*moments).support())
    # Agreement within tolerance is accepted (Type I may adopt the supplied
    # endpoints); the support never moves further than that tolerance.
    confirmed = from_moments(*moments, bounds=(lower + 1e-7, upper))
    assert confirmed.support() == pytest.approx((lower, upper), abs=1e-6)
    assert confirmed.stats(moments="mv") == pytest.approx(moments[:2], rel=1e-6)
    for wrong in [(0.0, 1.0), (lower, upper + 0.01), (lower, np.inf)]:
        with pytest.raises(MomentDomainError, match="inconsistent with the support"):
            from_moments(*moments, bounds=wrong)


@pytest.mark.parametrize("bounds", [(1.0, 0.0), (0.0, 0.0), (np.nan, 1.0), "ab", (0.0, 1.0, 2.0)])
def test_malformed_bounds_are_rejected(bounds):
    with pytest.raises(ValueError, match="bounds must"):
        from_moments(0.5, 0.05, 0.2, 2.2, bounds=bounds)


@pytest.mark.parametrize(
    "moments", [(0, 1, 0.5, 4), (0, 1, 1, 4.5), (0, 1, -1, 4.5), (0, 1, -1, 4.6)]
)
def test_bounds_are_checked_for_every_family(moments):
    support = tuple(float(v) for v in from_moments(*moments).support())
    assert from_moments(*moments, bounds=support).support() == support
    with pytest.raises(MomentDomainError, match="inconsistent with the support"):
        from_moments(*moments, bounds=(-1.0, 1.0))


@pytest.mark.parametrize(
    ("ptype", "params", "message"),
    [
        (PearsonType.NORMAL, {"scale": -1.0}, "positive"),
        (PearsonType.NORMAL, {"scale": 0.0}, "positive"),
        (PearsonType.NORMAL, {"loc": np.nan}, "must be finite"),
        (PearsonType.NORMAL, {"scale": np.inf}, "must be finite"),
        (PearsonType.III, {"k": 2.0, "theta": -1.0}, "positive"),
        (PearsonType.II, {"m": 2.0, "a": 1.0, "scale": -2.0}, "positive"),
    ],
)
def test_explicit_affine_parameters_are_validated(ptype, params, message):
    with pytest.raises(ValueError, match=message):
        get_dist(ptype, **params)


def test_unknown_explicit_parameter_names_the_valid_ones():
    with pytest.raises(
        TypeError, match=r"Unexpected parameter\(s\) 'a'.*'m', 'nu', 'loc', 'scale'"
    ):
        get_dist(PearsonType.IV, m=3.0, nu=1.0, a=1.0)


def test_infeasible_moments_raise_one_exception_type():
    assert issubclass(MomentDomainError, ValueError)
    with pytest.raises(MomentDomainError, match="Invalid moments"):
        from_moments(0, 1, 0, 1)


def test_fit_rejects_multidimensional_data():
    with pytest.raises(ValueError, match="one-dimensional"):
        fit(np.zeros((4, 4)))


def test_beta_bounds_cannot_replace_the_moment_implied_support():
    moments = (0.0, 1.0, 1.0, 3.0)
    for bounds in (None, (-1, 3)):
        dist = from_moments(*moments, bounds=bounds)
        np.testing.assert_allclose(dist.support(), [-1, 3], atol=1e-14)
        np.testing.assert_allclose(dist.stats(moments="mvsk"), [0, 1, 1, 0], atol=1e-14)
    with pytest.raises(MomentDomainError, match="inconsistent with the support"):
        from_moments(*moments, bounds=(-5, 5))


@pytest.mark.parametrize("skew", [0, 1, -2])
def test_continuous_domain_excludes_equality_and_the_interval_below(skew):
    from pearson_py import classify_type

    boundary = float(1 + skew**2)
    for kurt in (boundary, np.nextafter(boundary, 0)):
        for constructor in (classify_type, from_moments):
            with pytest.raises(MomentDomainError):
                constructor(0, 1, skew, kurt)
    assert classify_type(0, 1, skew, np.nextafter(boundary, np.inf)) in {
        PearsonType.I,
        PearsonType.VIII,
    }


@pytest.mark.parametrize("data", [[0, 0, 1], [0, 1, 1], [1.3, 2.7] * 10])
def test_two_point_samples_reject_roundoff_on_the_feasibility_boundary(data):
    with pytest.raises(MomentDomainError, match="two-point"):
        fit(data)


@pytest.mark.parametrize("kind", list(PearsonType))
def test_default_construction_freezes_every_family(kind):
    dist = get_dist(kind)
    assert dist.kind is kind
    np.testing.assert_allclose(dist.cdf(dist.ppf(0.5)), 0.5, atol=1e-10)
    assert np.isfinite(dist.entropy())
    assert dist.rvs(size=2, random_state=1).shape == (2,)


@pytest.mark.parametrize(
    "kind,kwargs,reference",
    [
        (PearsonType.IX, {"m": 0.5, "a": 2.5, "loc": -7}, stats.beta(1, 0.5, scale=2.5)),
        (PearsonType.XII, {"m": 3, "n": 4, "sigma": 2.5}, stats.beta(3, 4, scale=5)),
    ],
)
def test_bounded_entropy_includes_physical_scale(kind, kwargs, reference):
    assert get_dist(kind, **kwargs).entropy() == pytest.approx(reference.entropy())


@pytest.mark.parametrize(
    "kind,params",
    [
        (PearsonType.NORMAL, {"loc": [0, np.inf]}),
        (PearsonType.NORMAL, {"scale": [1, -1]}),
        (PearsonType.III, {"k": [1, -1]}),
        (PearsonType.III, {"theta": [[1], [np.nan]]}),
        (PearsonType.IX, {"m": [0.5, 1.0]}),
    ],
)
def test_invalid_elements_rejected_at_construction(kind, params):
    with pytest.raises(ValueError):
        get_dist(kind, **params)


def test_valid_broadcast_parameters_are_preserved():
    loc = np.array([[1.0], [-1.0]])
    dist = get_dist(PearsonType.III, k=[2, 3], theta=[1, 2], loc=loc)
    np.testing.assert_allclose(dist.mean(), loc + np.array([2.0, 6.0]))


@pytest.mark.parametrize("loc", [0.0, 2.0])
def test_student_raw_moment_existence_depends_on_order_and_df(loc):
    from pearson_py import TypeVII

    for dist in (get_dist(PearsonType.VII, nu=5, loc=loc), TypeVII(5, loc=loc)):
        assert np.isnan(dist.moment(5))
        assert dist.moment(6) == np.inf
        assert dist.moment(4) == pytest.approx(loc**4 + 10 * loc**2 + 25)
    # For nu=8, E[T^6]=15*8^3/(6*4*2)=160.
    assert get_dist(PearsonType.VII, nu=8).moment(6) == pytest.approx(160)
    np.testing.assert_allclose(
        get_dist(PearsonType.VII, nu=[5, 6, 8], loc=loc).moment(6),
        [np.inf, np.inf, loc**6 + 20 * loc**4 + 120 * loc**2 + 160],
    )


def test_lomax_lower_tail_preserves_representable_values():
    d = get_dist(PearsonType.XI, m=5)
    q = np.array([1e-200, 1e-17, 1e-10])
    np.testing.assert_allclose(d.cdf(q), -np.expm1(-5 * np.log1p(q)), atol=0, rtol=2e-14)
    np.testing.assert_allclose(d.ppf(q), np.expm1(-np.log1p(-q) / 5), atol=0, rtol=2e-14)


@pytest.mark.parametrize(
    "kind,params,density",
    [
        (PearsonType.XI, {"m": 5, "b": 2}, 2.5),
        (PearsonType.IX, {"m": 0.5, "a": 2}, 0.25),
        (PearsonType.VI, {"m": 0.5, "n": 5, "theta": 2}, np.inf),
        (PearsonType.VI, {"m": 1.0, "n": 5, "theta": 2}, 2.5),
        (PearsonType.VI, {"m": 2.0, "n": 5, "theta": 2}, 0.0),
    ],
)
def test_one_sided_lower_endpoint_density(kind, params, density):
    dist = get_dist(kind, **params, loc=3.0)
    lower = dist.support()[0]
    points = np.array([lower - 0.1, lower])
    np.testing.assert_allclose(dist.pdf(points), [0.0, density])
    np.testing.assert_allclose(np.exp(dist.logpdf(points)), [0.0, density])
