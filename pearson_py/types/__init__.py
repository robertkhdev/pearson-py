"""Type specification classes for pearson_py."""

from ._base import BasePearsonSpec
from .type0_normal import Type0NormalSpec
from .type1_beta import Type1BetaSpec
from .type2_symmetric_beta import Type2SymmetricBetaSpec
from .type3_gamma import Type3GammaSpec
from .type4_general import Type4Spec
from .type5_invgamma import Type5Spec
from .type6_betaprime import Type6Spec
from .type7_student_t import Type7StudentTSpec
from .type8_ushaped import Type8Spec
from .type9_onesided import Type9Spec
from .type10_exponential import Type10Spec
from .type11_pareto import Type11Spec
from .type12_betalogistic import Type12Spec

# Aliases for backward compatibility or convenience
Type0Spec = Type0NormalSpec
Type1Spec = Type1BetaSpec
Type2Spec = Type2SymmetricBetaSpec
Type3Spec = Type3GammaSpec
Type7Spec = Type7StudentTSpec

__all__ = [
    "BasePearsonSpec",
    "Type0NormalSpec",
    "Type0Spec",
    "Type1BetaSpec",
    "Type1Spec",
    "Type2Spec",
    "Type2SymmetricBetaSpec",
    "Type3GammaSpec",
    "Type3Spec",
    "Type4Spec",
    "Type5Spec",
    "Type6Spec",
    "Type7Spec",
    "Type7StudentTSpec",
    "Type8Spec",
    "Type9Spec",
    "Type10Spec",
    "Type11Spec",
    "Type12Spec",
]
