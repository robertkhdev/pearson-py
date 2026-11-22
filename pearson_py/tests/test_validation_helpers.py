"""Independent quadrature regression checks."""

import pytest
from scipy.stats import t

from pearson_py import PearsonType, from_moments, get_dist
from pearson_py.tests.pdf_moment_helpers import (
    adaptive_pdf_moments,
    numerical_pdf_moments,
    pearson_stats,
)

pytestmark = [pytest.mark.reference, pytest.mark.numerical]


def test_public_excess_is_converted_once_at_reference_boundary():
    law = from_moments(0, 1, 0, 3)
    assert law.stats(moments="k") == 0
    assert pearson_stats(law, moments="k") == 3
    assert pearson_stats(law) == pytest.approx((0, 1, 0, 3))


@pytest.mark.parametrize("tail", [4.01, 4.1, 4.5, 6.0])
def test_beta_prime_each_moment_has_its_own_endpoint_weight(tail):
    law = get_dist(PearsonType.VI, m=2.5, n=tail, theta=1.25, loc=0.5)
    assert numerical_pdf_moments(law) == pytest.approx((1, *pearson_stats(law)), rel=2e-7, abs=2e-8)


def test_physical_quadrature_resolves_near_fourth_student_tail():
    law = t(4.1, loc=-2, scale=1.5)
    expected = (1, -2, law.var(), 0, law.stats(moments="k") + 3)
    assert adaptive_pdf_moments(law) == pytest.approx(expected, rel=2e-8, abs=2e-8)
