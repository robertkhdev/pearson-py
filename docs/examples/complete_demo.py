#!/usr/bin/env python3
"""Explicitly construct each implemented family and inspect its public surface."""

import numpy as np

from pearson_py import PearsonType, get_dist


def main():
    cases = [
        (PearsonType.NORMAL, {"loc": 0, "scale": 1}),
        (PearsonType.I, {"a": 2, "b": 5, "loc": -1, "scale": 3}),
        (PearsonType.II, {"m": 2.5, "a": 3}),
        (PearsonType.III, {"k": 4, "theta": 1.5, "loc": -2}),
        (PearsonType.IV, {"m": 4, "nu": 0.5, "loc": 0.25, "scale": 1.5}),
        (PearsonType.V, {"m": 6, "beta": 2, "loc": 0.25}),
        (PearsonType.VI, {"m": 3, "n": 6, "theta": 2, "loc": -1}),
        (PearsonType.VII, {"nu": 9, "loc": 0.25, "scale": 1.5}),
        (PearsonType.VIII, {"m": 0.75, "a": 2}),
        (PearsonType.IX, {"m": 0.5, "a": 2, "loc": 0.25}),
        (PearsonType.X, {"theta": 1.5, "loc": -0.5}),
        (PearsonType.XI, {"m": 5, "b": 7, "loc": 3}),
        (PearsonType.XII, {"m": 3, "n": 4, "lambda_": 0.5, "sigma": 2}),
    ]
    q = np.array([0.1, 0.5, 0.9])
    for kind, params in cases:
        dist = get_dist(kind, **params)
        quantiles = dist.ppf(q)
        np.testing.assert_allclose(dist.cdf(quantiles), q, atol=1e-9)
        print(kind.name, "support", dist.support(), "mean", dist.mean(), "quantiles", quantiles)


if __name__ == "__main__":
    main()
