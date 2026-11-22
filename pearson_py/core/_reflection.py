"""Reflection of a frozen distribution about its requested finite mean."""

import math
from typing import Any

import numpy as np


class ReflectedDistribution:
    """Frozen-style law of ``center + (center - X)`` with direct tail swaps.

    This preserves positive scale parameters in the underlying one-sided law.
    It intentionally implements the full public frozen surface rather than
    forwarding numerical methods that would describe the unreflected law.
    """

    def __init__(self, base, center):
        self._base = base
        self.center = float(center)
        self.kind = base.kind

    def _reflect(self, value):
        return self.center + (self.center - np.asarray(value))

    def pdf(self, x):
        return self._base.pdf(self._reflect(x))

    def logpdf(self, x):
        return self._base.logpdf(self._reflect(x))

    def cdf(self, x):
        return self._base.sf(self._reflect(x))

    def logcdf(self, x):
        return self._base.logsf(self._reflect(x))

    def sf(self, x):
        return self._base.cdf(self._reflect(x))

    def logsf(self, x):
        return self._base.logcdf(self._reflect(x))

    def ppf(self, q):
        return self._reflect(self._base.isf(q))

    def isf(self, q):
        return self._reflect(self._base.ppf(q))

    def support(self):
        lower, upper = self._base.support()
        return float(self._reflect(upper)), float(self._reflect(lower))

    def mean(self):
        return float(self._reflect(self._base.mean()))

    def var(self):
        return self._base.var()

    def std(self):
        return self._base.std()

    def stats(self, moments="mv"):
        values = []
        for name in "mvsk":
            if name not in moments:
                continue
            value = self._base.stats(moments=name)
            if name == "m":
                value = self._reflect(value)
            elif name == "s":
                value = -value
            values.append(value)
        return tuple(values) if len(values) != 1 else values[0]

    def moment(self, order):
        if not np.isscalar(order):
            raise ValueError("Moment order must be a nonnegative integer")
        scalar_order: Any = order
        if not np.isfinite(scalar_order) or int(scalar_order) != scalar_order or scalar_order < 0:
            raise ValueError("Moment order must be a nonnegative integer")
        order = int(scalar_order)
        if order == 0:
            return 1.0
        mean, variance, skew, excess = self.stats(moments="mvsk")
        if order == 1:
            return mean
        if order == 2:
            return mean**2 + variance
        if order == 3:
            return mean**3 + 3 * mean * variance + skew * variance**1.5
        if order == 4:
            return (
                mean**4
                + 6 * mean**2 * variance
                + 4 * mean * skew * variance**1.5
                + (excess + 3) * variance**2
            )
        highest = self._base.moment(order)
        if not np.isfinite(highest):
            return (-1) ** order * highest
        center = np.longdouble(2) * np.longdouble(self.center)
        return float(
            sum(
                math.comb(order, k) * center ** (order - k) * (-1) ** k * self._base.moment(k)
                for k in range(order + 1)
            )
        )

    def entropy(self):
        return self._base.entropy()

    def rvs(self, size=None, random_state=None):
        result = self._reflect(self._base.rvs(size=size, random_state=random_state))
        return float(result) if np.ndim(result) == 0 else result

    def median(self):
        return self.ppf(0.5)

    def interval(self, confidence):
        confidence = np.asarray(confidence, dtype=float)
        if np.any((confidence < 0) | (confidence > 1)):
            raise ValueError("confidence must be between zero and one")
        tail = (1 - confidence) / 2
        return self.ppf(tail), self.isf(tail)

    def expect(self, func=None, lb=None, ub=None, conditional=False, **kwargs):
        lower, upper = self.support()
        lower = lower if lb is None else lb
        upper = upper if ub is None else ub
        function = (lambda x: x) if func is None else func
        return self._base.expect(
            lambda x: function(self._reflect(x)),
            lb=float(self._reflect(upper)),
            ub=float(self._reflect(lower)),
            conditional=conditional,
            **kwargs,
        )
