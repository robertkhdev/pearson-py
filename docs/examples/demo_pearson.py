#!/usr/bin/env python3
"""Construct a few Pearson distributions and check their requested moments."""

import numpy as np

from pearson_py import from_moments


def main():
    cases = [
        ("normal", (0.0, 1.0, 0.0, 3.0)),
        ("gamma", (2.0, 1.0, 1.0, 4.5)),
        ("reflected gamma", (2.0, 1.0, -1.0, 4.5)),
        ("Pearson IV", (0.0, 1.0, 0.5, 4.0)),
        ("Student t", (0.0, 2.0, 0.0, 4.5)),
    ]
    for label, moments in cases:
        dist = from_moments(*moments)
        actual = np.asarray(dist.stats(moments="mvsk"), dtype=float)
        actual[3] += 3  # Convert public excess kurtosis to Pearson input convention.
        np.testing.assert_allclose(actual, moments, atol=1e-9)
        q = np.array([0.1, 0.5, 0.9])
        np.testing.assert_allclose(dist.cdf(dist.ppf(q)), q, atol=1e-9)
        print(label, dist.kind.name, dist.ppf(q))


if __name__ == "__main__":
    main()
