"""Reflection of a one-sided frozen distribution."""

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
        if self.center == 0:
            return -np.asarray(value, dtype=float)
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

    def moment_exists(self, order, *, strict=False):
        return self._base.moment_exists(order, strict=strict)

    def moment_existence_limit(self, *, strict=False):
        return self._base.moment_existence_limit(strict=strict)

    def moment(self, order, *, strict=False):
        # Reflect the kernel before taking powers, avoiding cancellation in
        # a binomial expansion of shifted raw moments.
        return self._base._pearson_moments.evaluate(order, strict=strict, reflect_about=self.center)

    def entropy(self):
        return self._base.entropy()

    @property
    def random_state(self):
        return self._base.random_state

    @random_state.setter
    def random_state(self, seed):
        self._base.random_state = seed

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
