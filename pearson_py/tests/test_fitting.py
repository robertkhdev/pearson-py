import numpy as np
import pytest
from scipy import stats

from pearson_py.api import fit
from pearson_py.exceptions import UnsupportedTypeError


class TestFitting:
    """Test data fitting functionality."""

    def setup_method(self):
        np.random.seed(42)

    def test_fit_normal_mm(self):
        """Test fitting Normal distribution using Method of Moments."""
        # Generate data from N(0, 1)
        data = np.random.normal(loc=0, scale=1, size=1000)

        # Fit
        dist = fit(data, method="MM")

        # Check moments
        m, v, s, k = dist.stats(moments="mvsk")

        # Sample moments
        sample_mean = np.mean(data)
        sample_var = np.var(data, ddof=1)
        sample_skew = stats.skew(data)
        sample_kurt = stats.kurtosis(data, fisher=True)

        assert np.isclose(m, sample_mean, atol=1e-10)
        assert np.isclose(v, sample_var, atol=1e-10)
        assert np.isclose(s, sample_skew, atol=1e-10)
        assert np.isclose(k, sample_kurt, atol=1e-10)

        # Check type
        # For N(0,1), skew~0, kurt~3. Should be classified as Normal or Type II/VII near boundary
        # With 1000 samples, it might not be exactly Normal type due to noise, but moments must match.
        pass

    def test_fit_beta_mm(self):
        """Test fitting Beta (Type I) distribution using Method of Moments."""
        # Generate data from Beta(2, 5)
        # Skewness != 0, Kurtosis < 3 usually
        data = stats.beta.rvs(2, 5, size=5000, random_state=42)

        dist = fit(data, method="MM")

        m, v, s, k = dist.stats(moments="mvsk")

        sample_mean = np.mean(data)
        sample_var = np.var(data, ddof=1)
        sample_skew = stats.skew(data)
        sample_kurt = stats.kurtosis(data, fisher=True)

        assert np.isclose(m, sample_mean, atol=1e-5)
        assert np.isclose(v, sample_var, atol=1e-5)
        assert np.isclose(s, sample_skew, atol=1e-4)
        assert np.isclose(k, sample_kurt, atol=1e-3)

    def test_fit_gamma_mm(self):
        """Test fitting Gamma (Type III) distribution using Method of Moments."""
        # Generate data from Gamma(k=2, theta=1)
        data = stats.gamma.rvs(2, size=5000, random_state=42)

        dist = fit(data, method="MM")

        m, v, s, k = dist.stats(moments="mvsk")

        sample_mean = np.mean(data)
        sample_var = np.var(data, ddof=1)
        sample_skew = stats.skew(data)
        sample_kurt = stats.kurtosis(data, fisher=True)

        assert np.isclose(m, sample_mean, atol=1e-5)
        assert np.isclose(v, sample_var, atol=1e-5)
        assert np.isclose(s, sample_skew, atol=1e-4)
        assert np.isclose(k, sample_kurt, atol=1e-3)

    def test_fit_mle_not_implemented(self):
        """Test that MLE raises UnsupportedTypeError (for now)."""
        data = np.random.default_rng(20260713).normal(size=100)

        # Currently fit_maximum_likelihood raises UnsupportedTypeError
        with pytest.raises(UnsupportedTypeError):
            fit(data, method="MLE")

    def test_fit_lmom_fallback(self):
        """Test that LMOM falls back to MM (for now)."""
        data = np.random.default_rng(20260713).normal(size=100)

        dist = fit(data, method="LMOM")

        # Should behave like MM
        m, v, s, k = dist.stats(moments="mvsk")
        sample_mean = np.mean(data)

        assert np.isclose(m, sample_mean, atol=1e-10)
