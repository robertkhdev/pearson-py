"""Public API truthfulness around validation scope and unsupported fitting."""

from __future__ import annotations

import math

import numpy as np
import pytest

import pearson_py.api as api
from pearson_py.core._constraints import parse_constraint
from pearson_py.exceptions import UnsupportedTypeError
from pearson_py.types.type0_normal import Type0NormalSpec
from pearson_py.types.type1_beta import Type1BetaSpec
from pearson_py.types.type2_symmetric_beta import Type2SymmetricBetaSpec
from pearson_py.types.type3_gamma import Type3GammaSpec
from pearson_py.types.type4_general import Type4Spec
from pearson_py.types.type5_invgamma import Type5Spec
from pearson_py.types.type6_betaprime import Type6Spec
from pearson_py.types.type7_student_t import Type7StudentTSpec
from pearson_py.types.type8_ushaped import Type8Spec
from pearson_py.types.type9_onesided import Type9Spec
from pearson_py.types.type10_exponential import Type10Spec
from pearson_py.types.type11_pareto import Type11Spec
from pearson_py.types.type12_betalogistic import Type12Spec

pytestmark = [pytest.mark.core, pytest.mark.protocol]


INVALID_SPEC_CASES = (
    (Type0NormalSpec, {"scale": 0.0}),
    (Type1BetaSpec, {"a": 0.0}),
    (Type1BetaSpec, {"b": 0.0}),
    (Type1BetaSpec, {"scale": 0.0}),
    (Type2SymmetricBetaSpec, {"m": 0.0}),
    (Type2SymmetricBetaSpec, {"a": 0.0}),
    (Type3GammaSpec, {"k": 0.0}),
    (Type3GammaSpec, {"theta": 0.0}),
    (Type4Spec, {"m": 0.5}),
    (Type4Spec, {"scale": 0.0}),
    (Type5Spec, {"m": 0.0}),
    (Type5Spec, {"beta": 0.0}),
    (Type6Spec, {"m": 0.0}),
    (Type6Spec, {"n": 0.0}),
    (Type6Spec, {"theta": 0.0}),
    (Type7StudentTSpec, {"nu": 0.0}),
    (Type7StudentTSpec, {"scale": 0.0}),
    (Type8Spec, {"m": 0.0}),
    (Type8Spec, {"m": 1.1}),
    (Type8Spec, {"a": 0.0}),
    (Type9Spec, {"m": 0.0}),
    (Type9Spec, {"m": 1.0}),
    (Type9Spec, {"a": 0.0}),
    (Type10Spec, {"theta": 0.0}),
    (Type11Spec, {"m": 1.0}),
    (Type11Spec, {"b": 0.0}),
    (Type12Spec, {"m": 0.0}),
    (Type12Spec, {"n": 0.0}),
    (Type12Spec, {"sigma": 0.0}),
)


def test_fit_docstring_states_mle_and_lmom_limits() -> None:
    doc = api.fit.__doc__ or ""

    assert "MLE" in doc
    assert "UnsupportedTypeError" in doc
    assert "LMOM" in doc
    assert "method-of-moments fallback" in doc


def test_mle_remains_explicitly_unsupported() -> None:
    data = np.array([-1.0, 0.0, 0.5, 1.0, 2.0])

    with pytest.raises(UnsupportedTypeError, match="MLE fitting not yet implemented"):
        api.fit(data, method="MLE")


def test_lmom_is_currently_method_of_moments_fallback() -> None:
    data = np.array([-1.0, -0.5, 0.0, 0.5, 1.5, 2.0])

    mm = api.fit(data, method="MM")
    lmom = api.fit(data, method="LMOM")

    assert lmom.stats(moments="mvsk") == pytest.approx(mm.stats(moments="mvsk"))


@pytest.mark.parametrize(
    "spec_cls,kwargs",
    INVALID_SPEC_CASES,
    ids=[f"{spec_cls.__name__}:{next(iter(kwargs))}" for spec_cls, kwargs in INVALID_SPEC_CASES],
)
def test_concrete_specs_reject_invalid_shape_or_scale_parameters(
    spec_cls, kwargs: dict[str, float]
) -> None:
    with pytest.raises(ValueError):
        spec_cls(**kwargs)


ALL_SPEC_CLASSES = (
    Type0NormalSpec,
    Type1BetaSpec,
    Type2SymmetricBetaSpec,
    Type3GammaSpec,
    Type4Spec,
    Type5Spec,
    Type6Spec,
    Type7StudentTSpec,
    Type8Spec,
    Type9Spec,
    Type10Spec,
    Type11Spec,
    Type12Spec,
)

NON_FINITE_CASES = [
    (spec_cls, pdef["name"], bad_value)
    for spec_cls in ALL_SPEC_CLASSES
    for pdef in spec_cls.parameters
    for bad_value in (math.nan, math.inf, -math.inf)
]


@pytest.mark.parametrize(
    "spec_cls,param,bad_value",
    NON_FINITE_CASES,
    ids=[f"{cls.__name__}:{name}:{value}" for cls, name, value in NON_FINITE_CASES],
)
def test_concrete_specs_reject_non_finite_parameters(
    spec_cls, param: str, bad_value: float
) -> None:
    with pytest.raises(ValueError):
        spec_cls(**{param: bad_value})


def test_constraint_parser_covers_declared_grammar() -> None:
    unbounded = parse_constraint(None, "m")
    assert unbounded.contains(-1.0e300) and unbounded.contains(1.0e300)
    assert not unbounded.contains(math.inf)

    positive = parse_constraint("positive", "m")
    assert positive.contains(1.0e-300) and not positive.contains(0.0)
    assert not positive.contains(math.nan)

    strict = parse_constraint("m > 0.5", "m")
    assert strict.contains(0.5 + 1.0e-12) and not strict.contains(0.5)

    inclusive = parse_constraint("m >= 0.5", "m")
    assert inclusive.contains(0.5) and not inclusive.contains(0.5 - 1.0e-12)

    interval = parse_constraint("0 < m < 1", "m")
    assert interval.contains(0.5)
    assert not interval.contains(0.0) and not interval.contains(1.0)


def test_constraint_parser_fails_loudly_on_bad_metadata() -> None:
    with pytest.raises(ValueError, match="Unsupported constraint"):
        parse_constraint("m is nice", "m")
    with pytest.raises(ValueError, match="names parameter"):
        parse_constraint("n > 1", "m")


def test_check_param_values_matches_declared_constraints() -> None:
    assert Type9Spec._check_param_values(m=0.5, a=1.0)
    # "0 < m < 1" was previously dropped by the shape-domain parser.
    assert not Type9Spec._check_param_values(m=1.5, a=1.0)
    assert not Type9Spec._check_param_values(m=math.nan, a=1.0)
    assert not Type4Spec._check_param_values(m=0.4, nu=0.0)
    assert Type4Spec._check_param_values(m=2.5, nu=-1.0)
