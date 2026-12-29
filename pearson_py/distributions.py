"""
Generated distribution classes for pearson_py.

This module contains the SciPy-compatible distribution classes
generated from the Pearson specification classes.
"""

# Import and create distribution classes using build_generator
from .core._factory import build_generator
from .types.type0_normal import Type0NormalSpec
from .types.type1_beta import Type1BetaSpec
from .types.type2_symmetric_beta import Type2SymmetricBetaSpec
from .types.type3_gamma import Type3GammaSpec
from .types.type4_general import Type4Spec
from .types.type5_invgamma import Type5Spec
from .types.type6_betaprime import Type6Spec
from .types.type7_student_t import Type7StudentTSpec
from .types.type8_ushaped import Type8Spec
from .types.type9_onesided import Type9Spec
from .types.type10_exponential import Type10Spec
from .types.type11_pareto import Type11Spec
from .types.type12_betalogistic import Type12Spec

# Create the actual distribution classes
Normal = build_generator(Type0NormalSpec)
TypeI = build_generator(Type1BetaSpec)
TypeII = build_generator(Type2SymmetricBetaSpec)
TypeIII = build_generator(Type3GammaSpec)
TypeIV = build_generator(Type4Spec)
TypeV = build_generator(Type5Spec)
TypeVI = build_generator(Type6Spec)
TypeVII = build_generator(Type7StudentTSpec)
TypeVIII = build_generator(Type8Spec)
TypeIX = build_generator(Type9Spec)
TypeX = build_generator(Type10Spec)
TypeXI = build_generator(Type11Spec)
TypeXII = build_generator(Type12Spec)

__all__ = [
    "Normal",
    "TypeI",
    "TypeII",
    "TypeIII",
    "TypeIV",
    "TypeIX",
    "TypeV",
    "TypeVI",
    "TypeVII",
    "TypeVIII",
    "TypeX",
    "TypeXI",
    "TypeXII",
]
