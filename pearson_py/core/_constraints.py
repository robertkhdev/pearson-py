"""Shared parsing of the declarative parameter-constraint grammar.

Spec classes declare parameter constraints as short strings in their
``parameters`` metadata (e.g. ``"positive"``, ``"m > 0.5"``,
``"0 < m < 1"``). This module is the single interpreter for that grammar,
used both for value validation at spec construction and for deriving SciPy
shape-parameter domains.
"""

from __future__ import annotations

import math
import re
from typing import NamedTuple

__all__ = ["ConstraintBounds", "parse_constraint"]


class ConstraintBounds(NamedTuple):
    """Interval bounds parsed from a constraint string.

    Unbounded sides are represented as exclusive infinite bounds, which
    admit every finite value under ``contains``.
    """

    low: float
    high: float
    low_inclusive: bool
    high_inclusive: bool

    def contains(self, value: float) -> bool:
        """Return whether ``value`` satisfies the bounds. NaN never does."""
        if math.isnan(value):
            return False
        if value < self.low or (value == self.low and not self.low_inclusive):
            return False
        if value > self.high or (value == self.high and not self.high_inclusive):
            return False
        return True


_UNBOUNDED = ConstraintBounds(-math.inf, math.inf, False, False)
_GREATER_PATTERN = re.compile(r"^\s*(\w+)\s*(>=|>)\s*([-+0-9.eE]+)\s*$")
_RANGE_PATTERN = re.compile(r"^\s*([-+0-9.eE]+)\s*<\s*(\w+)\s*(<=|<)\s*([-+0-9.eE]+)\s*$")


def parse_constraint(constraint: str | None, name: str) -> ConstraintBounds:
    """Parse a constraint string for parameter ``name`` into interval bounds.

    Parameters
    ----------
    constraint : str or None
        One of ``None`` (unconstrained), ``"positive"``,
        ``"<name> > <c>"``, ``"<name> >= <c>"``, or a range with an open lower bound and an open or closed upper bound.
    name : str
        The parameter name the constraint belongs to; a mismatch between
        this and the name embedded in the constraint string is an error in
        the spec metadata.

    Raises
    ------
    ValueError
        If the constraint string is not in the supported grammar or names a
        different parameter. Unparseable constraints fail loudly instead of
        silently widening to an unconstrained domain.
    """
    if constraint is None:
        return _UNBOUNDED
    if constraint == "positive":
        return ConstraintBounds(0.0, math.inf, False, False)

    match = _GREATER_PATTERN.match(constraint)
    if match is not None:
        param, op, bound = match.groups()
        if param != name:
            raise ValueError(
                f"Constraint {constraint!r} names parameter {param!r}, expected {name!r}"
            )
        return ConstraintBounds(float(bound), math.inf, op == ">=", False)

    match = _RANGE_PATTERN.match(constraint)
    if match is not None:
        low, param, operator, high = match.groups()
        if param != name:
            raise ValueError(
                f"Constraint {constraint!r} names parameter {param!r}, expected {name!r}"
            )
        return ConstraintBounds(float(low), float(high), False, operator == "<=")

    raise ValueError(f"Unsupported constraint {constraint!r} for parameter {name!r}")
