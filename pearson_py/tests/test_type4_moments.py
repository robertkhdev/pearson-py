"""
Tests for Type IV distribution exact moment formulas.

Validates the Pearson 1916 formulas for:
- mean = λ - αν/r where r = 2(m-1)
- var = α²((r+1)² + ν²) / (r²(r-1))
- skew = -4ν(r+1)√(r-1) / (r(r-2)√A) where A = (r+1)² + ν²
- kurt = 3(r-1)(r(r+6) + ν²(r+2)) / ((r-2)(r-3)A)
"""

import numpy as np
import pytest
from scipy import integrate

from pearson_py.types.type4_general import Type4Spec


class TestType4ExactMoments:
    """Test that analytic moment formulas match numerical integration."""

    @pytest.fixture
    def standard_type4(self):
        """Standard Type IV with m=4, nu=1, alpha=1, lambda_=0."""
        return Type4Spec(m=4.0, nu=1.0, alpha=1.0, lambda_=0.0)

    @pytest.fixture
    def asymmetric_type4(self):
        """Asymmetric Type IV with larger nu."""
        return Type4Spec(m=5.0, nu=2.5, alpha=2.0, lambda_=3.0)

    @pytest.fixture
    def symmetric_type4(self):
        """Symmetric Type IV (nu=0, becomes Type VII/Student-t like)."""
        return Type4Spec(m=4.0, nu=0.0, alpha=1.0, lambda_=0.0)

    def _numerical_mean(self, spec: Type4Spec) -> float:
        """Compute mean via numerical integration."""

        def integrand(x):
            return x * spec.pdf(x)

        result, _ = integrate.quad(integrand, -np.inf, np.inf, limit=200)
        return result

    def _numerical_variance(self, spec: Type4Spec, mean: float) -> float:
        """Compute variance via numerical integration."""

        def integrand(x):
            return (x - mean) ** 2 * spec.pdf(x)

        result, _ = integrate.quad(integrand, -np.inf, np.inf, limit=200)
        return result

    def _numerical_skewness(self, spec: Type4Spec, mean: float, std: float) -> float:
        """Compute skewness via numerical integration."""

        def integrand(x):
            return ((x - mean) / std) ** 3 * spec.pdf(x)

        result, _ = integrate.quad(integrand, -np.inf, np.inf, limit=200)
        return result

    def _numerical_kurtosis(self, spec: Type4Spec, mean: float, std: float) -> float:
        """Compute kurtosis (β₂) via numerical integration."""

        def integrand(x):
            return ((x - mean) / std) ** 4 * spec.pdf(x)

        result, _ = integrate.quad(integrand, -np.inf, np.inf, limit=200)
        return result

    def test_mean_formula_standard(self, standard_type4):
        """Test mean formula for standard parameters."""
        spec = standard_type4
        analytic_mean = spec.mean()
        numerical_mean = self._numerical_mean(spec)

        # Should match within 1% or 0.01 absolute
        assert np.isclose(analytic_mean, numerical_mean, rtol=0.01, atol=0.01), (
            f"Mean mismatch: analytic={analytic_mean}, numerical={numerical_mean}"
        )

    def test_mean_formula_asymmetric(self, asymmetric_type4):
        """Test mean formula for asymmetric case."""
        spec = asymmetric_type4
        analytic_mean = spec.mean()
        numerical_mean = self._numerical_mean(spec)

        assert np.isclose(analytic_mean, numerical_mean, rtol=0.01, atol=0.01), (
            f"Mean mismatch: analytic={analytic_mean}, numerical={numerical_mean}"
        )

    def test_mean_formula_symmetric(self, symmetric_type4):
        """Test mean formula for symmetric case (nu=0)."""
        spec = symmetric_type4
        analytic_mean = spec.mean()
        numerical_mean = self._numerical_mean(spec)

        # For nu=0, mean should equal lambda_
        assert np.isclose(analytic_mean, spec.lambda_, rtol=1e-10), (
            "For nu=0, mean should equal lambda_"
        )
        assert np.isclose(analytic_mean, numerical_mean, rtol=0.01, atol=0.01), (
            f"Mean mismatch: analytic={analytic_mean}, numerical={numerical_mean}"
        )

    def test_variance_formula_standard(self, standard_type4):
        """Test variance formula for standard parameters."""
        spec = standard_type4
        analytic_var = spec.var()
        numerical_mean = self._numerical_mean(spec)
        numerical_var = self._numerical_variance(spec, numerical_mean)

        assert np.isclose(analytic_var, numerical_var, rtol=0.05, atol=0.01), (
            f"Variance mismatch: analytic={analytic_var}, numerical={numerical_var}"
        )

    def test_variance_formula_asymmetric(self, asymmetric_type4):
        """Test variance formula for asymmetric case."""
        spec = asymmetric_type4
        analytic_var = spec.var()
        numerical_mean = self._numerical_mean(spec)
        numerical_var = self._numerical_variance(spec, numerical_mean)

        assert np.isclose(analytic_var, numerical_var, rtol=0.05, atol=0.01), (
            f"Variance mismatch: analytic={analytic_var}, numerical={numerical_var}"
        )

    def test_skewness_formula_standard(self, standard_type4):
        """Test skewness formula for standard parameters."""
        spec = standard_type4
        analytic_skew = spec.skew()

        numerical_mean = self._numerical_mean(spec)
        numerical_var = self._numerical_variance(spec, numerical_mean)
        numerical_skew = self._numerical_skewness(spec, numerical_mean, np.sqrt(numerical_var))

        assert np.isclose(analytic_skew, numerical_skew, rtol=0.1, atol=0.05), (
            f"Skewness mismatch: analytic={analytic_skew}, numerical={numerical_skew}"
        )

    def test_skewness_formula_symmetric(self, symmetric_type4):
        """Test that skewness is zero for nu=0."""
        spec = symmetric_type4
        analytic_skew = spec.skew()

        assert np.isclose(analytic_skew, 0.0, atol=1e-10), (
            f"For nu=0, skewness should be 0, got {analytic_skew}"
        )

    def test_kurtosis_formula_standard(self, standard_type4):
        """Test kurtosis formula for standard parameters."""
        spec = standard_type4
        analytic_kurt = spec.kurt()

        numerical_mean = self._numerical_mean(spec)
        numerical_var = self._numerical_variance(spec, numerical_mean)
        numerical_kurt = self._numerical_kurtosis(spec, numerical_mean, np.sqrt(numerical_var))

        assert np.isclose(analytic_kurt, numerical_kurt, rtol=0.1, atol=0.1), (
            f"Kurtosis mismatch: analytic={analytic_kurt}, numerical={numerical_kurt}"
        )

    def test_moment_existence_conditions(self):
        """Test that moments return nan/inf when they shouldn't exist."""
        # m = 0.8: mean should be nan (need m > 1)
        spec_low_m = Type4Spec(m=0.8, nu=0.0, alpha=1.0, lambda_=0.0)
        assert np.isnan(spec_low_m.mean())

        # m = 1.2: variance should be inf (need m > 3/2)
        spec_no_var = Type4Spec(m=1.2, nu=0.0, alpha=1.0, lambda_=0.0)
        assert spec_no_var.var() == np.inf

        # m = 1.8: skewness should be nan (need m > 2)
        spec_no_skew = Type4Spec(m=1.8, nu=1.0, alpha=1.0, lambda_=0.0)
        assert np.isnan(spec_no_skew.skew())

        # m = 2.2: kurtosis should be nan (need m > 5/2)
        spec_no_kurt = Type4Spec(m=2.2, nu=1.0, alpha=1.0, lambda_=0.0)
        assert np.isnan(spec_no_kurt.kurt())


class TestType4FromMoments:
    """Test from_moments round-trip accuracy."""

    def test_round_trip_standard(self):
        """Test that from_moments recovers original moments."""
        # Create a spec with known parameters
        original = Type4Spec(m=4.0, nu=1.0, alpha=1.5, lambda_=2.0)

        # Get its moments
        mean = original.mean()
        var = original.var()
        skew = original.skew()
        kurt = original.kurt()

        # Reconstruct from moments
        recovered = Type4Spec.from_moments(mean, var, skew, kurt)

        # Check moments match (within 10% tolerance)
        assert np.isclose(recovered.mean(), mean, rtol=0.1), (
            f"Mean: expected {mean}, got {recovered.mean()}"
        )
        assert np.isclose(recovered.var(), var, rtol=0.1), (
            f"Var: expected {var}, got {recovered.var()}"
        )
        assert np.isclose(recovered.skew(), skew, rtol=0.2), (
            f"Skew: expected {skew}, got {recovered.skew()}"
        )
        assert np.isclose(recovered.kurt(), kurt, rtol=0.2), (
            f"Kurt: expected {kurt}, got {recovered.kurt()}"
        )

    def test_round_trip_symmetric(self):
        """Test round-trip for symmetric distribution (nu=0)."""
        original = Type4Spec(m=5.0, nu=0.0, alpha=2.0, lambda_=0.0)

        mean = original.mean()
        var = original.var()
        skew = original.skew()
        kurt = original.kurt()

        recovered = Type4Spec.from_moments(mean, var, skew, kurt)

        # For symmetric case, skewness should be very small
        assert abs(recovered.skew()) < 0.1, f"Expected near-zero skewness, got {recovered.skew()}"
        assert np.isclose(recovered.kurt(), kurt, rtol=0.2)

    def test_from_moments_various_kurtosis(self):
        """Test from_moments for various kurtosis levels."""
        test_cases = [
            {"mean": 0.0, "var": 1.0, "skew": 0.5, "kurt": 4.0},
            {"mean": 1.0, "var": 2.0, "skew": -0.8, "kurt": 5.0},
            {"mean": -2.0, "var": 0.5, "skew": 1.0, "kurt": 6.0},
        ]

        for case in test_cases:
            spec = Type4Spec.from_moments(**case)

            # Should produce valid distribution
            assert spec.m > 2.5, f"m should be > 2.5, got {spec.m}"
            assert spec.alpha > 0, f"alpha should be positive, got {spec.alpha}"

            # Moments should approximately match
            assert np.isclose(spec.mean(), case["mean"], rtol=0.15, atol=0.1), (
                f"Mean mismatch for {case}"
            )


class TestType4SpecialCases:
    """Test special cases and edge conditions."""

    def test_type_vii_limit(self):
        """When nu=0, Type IV reduces to Type VII (Student-t like)."""
        spec = Type4Spec(m=4.0, nu=0.0, alpha=1.0, lambda_=0.0)

        # Should be symmetric
        assert spec.mean() == spec.lambda_
        assert spec.skew() == 0.0

        # Kurtosis should match Type VII formula: β₂ = 3 + 6/(r-3) where r = 2(m-1)
        r = 2 * (spec.m - 1)  # r = 6
        expected_kurt = 3 + 6 / (r - 3)  # = 3 + 6/3 = 5
        assert np.isclose(spec.kurt(), expected_kurt, rtol=1e-10), (
            f"Expected kurt={expected_kurt}, got {spec.kurt()}"
        )

    def test_large_m_approaches_normal(self):
        """For large m, distribution should approach normal."""
        # Large m means low kurtosis, approaching 3
        spec = Type4Spec(m=50.0, nu=0.0, alpha=1.0, lambda_=0.0)

        # Kurtosis should be close to 3
        assert spec.kurt() < 3.5, f"Expected kurtosis near 3, got {spec.kurt()}"

        # Skewness should be 0 for nu=0
        assert spec.skew() == 0.0

    def test_pdf_integrates_to_one(self):
        """PDF should integrate to 1."""
        spec = Type4Spec(m=4.0, nu=1.0, alpha=1.0, lambda_=0.0)

        integral, _ = integrate.quad(spec.pdf, -np.inf, np.inf, limit=200)

        assert np.isclose(integral, 1.0, rtol=0.01), f"PDF integral should be 1, got {integral}"


class TestType4ScipyProtocol:
    """Test SciPy protocol methods: logpdf, sf, isf, entropy, rvs."""

    @pytest.fixture
    def spec(self):
        """Standard Type IV for testing."""
        return Type4Spec(m=4.0, nu=1.0, alpha=1.5, lambda_=2.0)

    def test_logpdf_matches_log_pdf(self, spec):
        """logpdf should equal log(pdf) for moderate values."""
        test_points = [0.0, 1.0, 2.0, 3.0, 4.0, -1.0]
        for x in test_points:
            logpdf_val = spec.logpdf(x)
            log_pdf_val = np.log(spec.pdf(x))
            assert np.isclose(logpdf_val, log_pdf_val, rtol=1e-10), (
                f"logpdf mismatch at x={x}: {logpdf_val} vs {log_pdf_val}"
            )

    def test_logpdf_handles_tails(self, spec):
        """logpdf should be finite in tails where pdf might underflow."""
        # Test far tail
        x_far = spec.lambda_ + 20 * spec.alpha
        logpdf_val = spec.logpdf(x_far)
        assert np.isfinite(logpdf_val), f"logpdf should be finite at x={x_far}"
        assert logpdf_val < 0, "logpdf should be negative (pdf < 1)"

    def test_sf_plus_cdf_equals_one(self, spec):
        """sf(x) + cdf(x) should equal 1."""
        test_points = [0.0, 1.0, 2.0, 3.0, 5.0, -2.0]
        for x in test_points:
            sf_val = spec.sf(x)
            cdf_val = spec.cdf(x)
            # rtol=1e-5 accounts for interpolation-based CDF (~100x faster)
            assert np.isclose(sf_val + cdf_val, 1.0, rtol=1e-5), (
                f"sf + cdf != 1 at x={x}: {sf_val} + {cdf_val} = {sf_val + cdf_val}"
            )

    def test_sf_is_decreasing(self, spec):
        """Survival function should be monotonically decreasing."""
        x_vals = np.linspace(spec.lambda_ - 3 * spec.alpha, spec.lambda_ + 3 * spec.alpha, 20)
        sf_vals = [spec.sf(x) for x in x_vals]

        for i in range(len(sf_vals) - 1):
            assert sf_vals[i] >= sf_vals[i + 1], (
                f"sf not decreasing: sf({x_vals[i]})={sf_vals[i]} < sf({x_vals[i + 1]})={sf_vals[i + 1]}"
            )

    def test_isf_inverts_sf(self, spec):
        """isf(sf(x)) should equal x."""
        test_points = [1.0, 2.0, 3.0, 4.0]
        for x in test_points:
            sf_val = spec.sf(x)
            recovered_x = spec.isf(sf_val)
            assert np.isclose(recovered_x, x, rtol=0.01), (
                f"isf(sf({x})) = {recovered_x}, expected {x}"
            )

    def test_isf_boundary_values(self, spec):
        """isf(0) = inf, isf(1) = -inf."""
        assert spec.isf(0) == np.inf
        assert spec.isf(1) == -np.inf

    def test_entropy_is_positive(self, spec):
        """Entropy should be positive for continuous distributions."""
        h = spec.entropy()
        assert h > 0, f"Entropy should be positive, got {h}"

    def test_entropy_increases_with_scale(self):
        """Entropy should increase when scale increases."""
        spec1 = Type4Spec(m=4.0, nu=1.0, alpha=1.0, lambda_=0.0)
        spec2 = Type4Spec(m=4.0, nu=1.0, alpha=2.0, lambda_=0.0)

        h1 = spec1.entropy()
        h2 = spec2.entropy()

        assert h2 > h1, f"Entropy should increase with scale: H(α=1)={h1}, H(α=2)={h2}"

    def test_rvs_generates_correct_count(self, spec):
        """rvs(size=n) should return n samples."""
        samples = spec.rvs(size=100, random_state=42)
        assert len(samples) == 100

    def test_rvs_scalar_and_shape_semantics(self, spec):
        """rvs follows SciPy semantics: None -> scalar, size=1 -> shape (1,)."""
        scalar = spec.rvs(random_state=42)
        assert np.isscalar(scalar)

        single = spec.rvs(size=1, random_state=42)
        assert single.shape == (1,)
        assert scalar == single[0]

    def test_rvs_accepts_generator_and_randomstate(self, spec):
        """rvs accepts int seeds, Generators, and legacy RandomState."""
        from_seed = spec.rvs(size=5, random_state=99)
        from_generator = spec.rvs(size=5, random_state=np.random.default_rng(99))
        np.testing.assert_array_equal(from_seed, from_generator)

        legacy = spec.rvs(size=5, random_state=np.random.RandomState(99))
        assert legacy.shape == (5,)

    def test_rvs_reproducible(self, spec):
        """rvs should be reproducible with same random_state."""
        samples1 = spec.rvs(size=10, random_state=12345)
        samples2 = spec.rvs(size=10, random_state=12345)
        np.testing.assert_array_equal(samples1, samples2)

    def test_rvs_sample_mean_variance(self, spec):
        """Sample mean and variance should approximate theoretical values."""
        samples = spec.rvs(size=10000, random_state=42)

        sample_mean = np.mean(samples)
        sample_var = np.var(samples, ddof=1)

        theo_mean = spec.mean()
        theo_var = spec.var()

        # Allow 15% relative error for mean, 25% for variance due to sampling noise
        # (Type IV has heavy tails, making variance estimation noisier)
        assert np.isclose(sample_mean, theo_mean, rtol=0.15), (
            f"Sample mean {sample_mean} differs from theoretical {theo_mean}"
        )
        assert np.isclose(sample_var, theo_var, rtol=0.25), (
            f"Sample variance {sample_var} differs from theoretical {theo_var}"
        )


class TestType4Vectorization:
    """Test vectorized methods."""

    @pytest.fixture
    def spec(self):
        return Type4Spec(m=4.0, nu=1.0, alpha=1.5, lambda_=2.0)

    def test_pdf_vec_matches_scalar(self, spec):
        """Vectorized PDF should match scalar PDF."""
        x = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, 5.0])
        vec_result = spec.pdf_vec(x)
        scalar_result = np.array([spec.pdf(xi) for xi in x])
        np.testing.assert_allclose(vec_result, scalar_result, rtol=1e-10)

    def test_logpdf_vec_matches_scalar(self, spec):
        """Vectorized logPDF should match scalar logPDF."""
        x = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, 5.0])
        vec_result = spec.logpdf_vec(x)
        scalar_result = np.array([spec.logpdf(xi) for xi in x])
        np.testing.assert_allclose(vec_result, scalar_result, rtol=1e-10)

    def test_cdf_vec_matches_scalar(self, spec):
        """Vectorized CDF should match scalar CDF."""
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        vec_result = spec.cdf_vec(x)
        scalar_result = np.array([spec.cdf(xi) for xi in x])
        np.testing.assert_allclose(vec_result, scalar_result, rtol=1e-6)

    def test_ppf_vec_matches_scalar(self, spec):
        """Vectorized PPF should match scalar PPF."""
        q = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
        vec_result = spec.ppf_vec(q)
        scalar_result = np.array([spec.ppf(qi) for qi in q])
        # rtol=1e-5 accounts for interpolation-based PPF (~100x faster)
        np.testing.assert_allclose(vec_result, scalar_result, rtol=1e-5)

    def test_pdf_vec_2d_array(self, spec):
        """Vectorized PDF should handle 2D arrays."""
        x = np.array([[0.0, 1.0], [2.0, 3.0]])
        result = spec.pdf_vec(x)
        assert result.shape == x.shape


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
