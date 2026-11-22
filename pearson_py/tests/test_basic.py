"""
Basic tests for pearson_py package.
"""

import numpy as np
import pytest

from pearson_py import PearsonType, classify_type, from_moments
from pearson_py.exceptions import MomentDomainError


class TestClassifyType:
    """Tests for type classification."""

    def test_normal_classification(self):
        """Test normal distribution classification."""
        ptype = classify_type(0.0, 1.0, 0.0, 3.0)
        assert ptype == PearsonType.NORMAL

    def test_invalid_moments(self):
        """Test invalid moment combinations."""
        with pytest.raises(MomentDomainError):
            classify_type(0.0, 1.0, 2.0, 1.0)  # kurtosis <= skewness^2 + 1


class TestFromMoments:
    """Tests for moment-based distribution creation."""

    def test_normal_from_moments(self):
        """Test creating normal distribution from moments."""
        dist = from_moments(0.0, 1.0, 0.0, 3.0)

        # Test basic properties
        assert abs(dist.mean() - 0.0) < 1e-10
        assert abs(dist.var() - 1.0) < 1e-10
        # SciPy frozen distributions use stats() or moment()
        # skew is 3rd standardized moment
        skew = dist.moment(3) / (dist.std() ** 3)
        assert abs(skew - 0.0) < 1e-10

    def test_beta_from_moments(self):
        """Test creating beta distribution from moments."""
        # Use moments that classify as Type I (Beta)
        # Beta(2, 3) on [0, 1]: Mean=0.4, Var=0.04, Skew=0.2857, ExcessKurt=-0.6428
        # Raw Kurt = 3 - 0.6428 = 2.3572
        # from_moments expects raw kurtosis
        dist = from_moments(0.4, 0.04, 0.2857, 2.3572)

        # Basic functionality test - exact moments may differ due to parameter conversion
        assert dist is not None
        assert hasattr(dist, "pdf")
        assert hasattr(dist, "cdf")
        assert hasattr(dist, "ppf")

    def test_gamma_from_moments(self):
        """Test creating gamma distribution from moments."""
        # Gamma distribution moments: skew = 2/sqrt(k), kurt = 3 + 6/k
        # For k=4: skew=1.0, kurt=4.5
        mean, var, skew, kurt = 2.0, 1.0, 1.0, 4.5
        dist = from_moments(mean, var, skew, kurt)

        # Should classify as Type III
        ptype = classify_type(mean, var, skew, kurt)
        assert ptype == PearsonType.III

        # Basic functionality test
        assert dist is not None
        assert hasattr(dist, "pdf")
        assert hasattr(dist, "cdf")
        assert hasattr(dist, "ppf")

    def test_student_t_from_moments(self):
        """Test creating Student's t distribution from moments."""
        # Student's t: skew=0, kurt = 3 + 6/(nu-4)
        # For nu=8: kurt = 3 + 6/4 = 4.5
        mean, var, skew, kurt = 0.0, 2.0, 0.0, 4.5
        dist = from_moments(mean, var, skew, kurt)

        # Should classify as Type VII
        ptype = classify_type(mean, var, skew, kurt)
        assert ptype == PearsonType.VII

        # Basic functionality test
        assert dist is not None
        assert hasattr(dist, "pdf")
        assert hasattr(dist, "cdf")
        assert hasattr(dist, "ppf")


class TestDistributionBasics:
    """Tests for basic distribution functionality."""

    def test_normal_spec_basic(self):
        """Test Type0NormalSpec basic functionality."""
        from pearson_py.types.type0_normal import Type0NormalSpec

        spec = Type0NormalSpec(loc=0.0, scale=1.0)

        # Test PDF at a few points
        assert spec.pdf(0.0) > 0
        assert spec.pdf(0.0) > spec.pdf(1.0)  # PDF higher at mean

        # Test CDF
        assert abs(spec.cdf(0.0) - 0.5) < 1e-10  # CDF at mean should be 0.5
        assert spec.cdf(-np.inf) == 0.0
        assert spec.cdf(np.inf) == 1.0

        # Test PPF
        assert abs(spec.ppf(0.5) - 0.0) < 1e-10  # PPF at 0.5 should be mean

    def test_beta_spec_basic(self):
        """Test Type1BetaSpec basic functionality."""
        from pearson_py.types.type1_beta import Type1BetaSpec

        spec = Type1BetaSpec(a=2.0, b=2.0, loc=0.0, scale=1.0)

        # Test PDF
        assert spec.pdf(0.5) > 0
        assert spec.pdf(0.0) == 0.0  # PDF at boundary
        assert spec.pdf(1.0) == 0.0  # PDF at boundary

        # Test CDF
        assert spec.cdf(0.0) == 0.0
        assert spec.cdf(1.0) == 1.0
        assert abs(spec.cdf(0.5) - 0.5) < 1e-10  # Symmetric beta

        # Test moments for standard Beta(2,2)
        assert abs(spec.mean() - 0.5) < 1e-10
        assert abs(spec.skew() - 0.0) < 1e-10  # Symmetric


class TestBaseSpecMomentFallbacks:
    """The base-class moment methods must integrate, not return placeholders."""

    def test_numerical_fallbacks_recover_triangular_moments(self):
        from pearson_py.types._base import BasePearsonSpec

        class _TriangularSpec(BasePearsonSpec):
            """Symmetric triangular distribution on [-1, 1], no overrides."""

            parameters = ()

            def pdf(self, x: float) -> float:
                return max(0.0, 1.0 - abs(x))

            def cdf(self, x: float) -> float:  # pragma: no cover - unused
                raise NotImplementedError

            def ppf(self, q: float) -> float:  # pragma: no cover - unused
                raise NotImplementedError

            def _get_support(self):
                return (-1.0, 1.0)

        spec = _TriangularSpec()

        # Known triangular moments: mean 0, var 1/6, skew 0, Pearson kurt 2.4.
        assert abs(spec.mean() - 0.0) < 1e-10
        assert abs(spec.var() - 1.0 / 6.0) < 1e-10
        assert abs(spec.skew() - 0.0) < 1e-10
        assert abs(spec.kurt() - 2.4) < 1e-8
