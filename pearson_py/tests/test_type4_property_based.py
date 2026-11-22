"""Property-based tests specifically for Pearson Type IV.

These focus on invariants for the Type IV implementation, especially the
interpolation-based CDF/PPF.

Goals:
- Catch regressions across a wide parameter range
- Keep tests fast and non-flaky (moderate example count, no huge integrations)
"""

from __future__ import annotations

import numpy as np
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from pearson_py.types.type4_general import Type4Spec

finite_float = st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False)
positive_float = st.floats(min_value=1e-3, max_value=20.0, allow_nan=False, allow_infinity=False)


@st.composite
def type4_params(draw):
    """Generate valid Type IV parameters in a numerically stable region."""
    # m > 0.5 for proper distribution; keep well away from 0.5 to avoid
    # numerically difficult tail integrals in property tests.
    # Keep away from m≈1 where the CDF tail integrals get very ill-conditioned.
    m = draw(st.floats(min_value=1.2, max_value=15.0, allow_nan=False, allow_infinity=False))

    # nu can be any real, but extreme values with small m can stress numerics.
    nu = draw(st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False))

    alpha = draw(positive_float)
    lambda_ = draw(finite_float)

    # Avoid the worst-conditioned corner: m very close to 0.5 with huge |nu|.
    assume(not (m < 1.0 and abs(nu) > 8.0))

    return m, nu, alpha, lambda_


class TestType4Properties:
    @given(type4_params())
    @settings(max_examples=80, deadline=5000)
    def test_cdf_bounds_and_monotone(self, params):
        m, nu, alpha, lambda_ = params
        spec = Type4Spec(m=m, nu=nu, alpha=alpha, lambda_=lambda_)

        # Check bounds + monotonicity over a moderate domain.
        x0 = lambda_ - 3.0 * alpha
        x1 = lambda_ - 1.0 * alpha
        x2 = lambda_
        x3 = lambda_ + 1.0 * alpha
        x4 = lambda_ + 3.0 * alpha

        c0, c1, c2, c3, c4 = (spec.cdf(x) for x in (x0, x1, x2, x3, x4))

        for c in (c0, c1, c2, c3, c4):
            assert 0.0 <= c <= 1.0

        assert c0 <= c1 <= c2 <= c3 <= c4

    @given(type4_params())
    @settings(max_examples=80, deadline=5000)
    def test_sf_is_one_minus_cdf(self, params):
        m, nu, alpha, lambda_ = params
        spec = Type4Spec(m=m, nu=nu, alpha=alpha, lambda_=lambda_)

        # With interpolation and tail integrations, tiny discrepancies are expected.
        # Keep a tight but realistic tolerance.
        test_x = [lambda_ - 2 * alpha, lambda_, lambda_ + 2 * alpha]
        for x in test_x:
            c = spec.cdf(x)
            s = spec.sf(x)
            assert np.isfinite(c) and np.isfinite(s)
            assert np.isclose(c + s, 1.0, rtol=1e-5, atol=1e-10)

    @given(
        type4_params(),
        st.floats(min_value=0.01, max_value=0.99, allow_nan=False, allow_infinity=False),
    )
    @settings(max_examples=60, deadline=7000)
    def test_cdf_ppf_roundtrip_mid_quantiles(self, params, q):
        m, nu, alpha, lambda_ = params
        spec = Type4Spec(m=m, nu=nu, alpha=alpha, lambda_=lambda_)

        x = spec.ppf(q)
        assume(np.isfinite(x))
        q2 = spec.cdf(x)

        # Interpolation + Newton refinement should be close for mid-quantiles.
        assert abs(q2 - q) < 5e-4

    @given(
        type4_params(),
        st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
    @settings(max_examples=60, deadline=7000)
    def test_ppf_cdf_roundtrip_on_scaled_domain(self, params, t):
        m, nu, alpha, lambda_ = params
        spec = Type4Spec(m=m, nu=nu, alpha=alpha, lambda_=lambda_)

        x = lambda_ + t * alpha
        q = spec.cdf(x)
        assume(0.001 < q < 0.999)

        x2 = spec.ppf(q)
        assume(np.isfinite(x2))

        # Quantile inversion on a moderate domain should be tight.
        assert abs(x2 - x) <= 5e-3 * max(1.0, alpha)


class TestType4VectorizationProperties:
    @given(type4_params())
    @settings(max_examples=40, deadline=7000)
    def test_vec_matches_scalar_on_grid(self, params):
        m, nu, alpha, lambda_ = params
        spec = Type4Spec(m=m, nu=nu, alpha=alpha, lambda_=lambda_)

        x = np.linspace(lambda_ - 4 * alpha, lambda_ + 4 * alpha, 21)
        c_vec = spec.cdf_vec(x)
        c_sca = np.array([spec.cdf(xi) for xi in x])
        np.testing.assert_allclose(c_vec, c_sca, rtol=1e-6, atol=1e-12)

        q = np.linspace(0.05, 0.95, 21)
        p_vec = spec.ppf_vec(q)
        p_sca = np.array([spec.ppf(qi) for qi in q])
        np.testing.assert_allclose(p_vec, p_sca, rtol=1e-5, atol=1e-10)
