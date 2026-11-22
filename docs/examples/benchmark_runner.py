#!/usr/bin/env python3
"""Reproducible workload timings; numerical failures are never discarded."""

import argparse
import json
import platform
import time

import numpy as np
import scipy

from pearson_py import from_moments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.size < 1 or args.repeats < 1:
        parser.error("size and repeats must be positive")
    report = {
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "platform": platform.platform(),
        "size": args.size, "repeats": args.repeats, "results": [],
    }
    for moments in [(0, 1, 0, 3), (2, 1, 1, 4.5), (0, 1, 0.5, 4)]:
        start = time.perf_counter()
        dist = from_moments(*moments)
        construction = time.perf_counter() - start
        q = np.linspace(0.01, 0.99, args.size)
        x = dist.ppf(q)
        np.testing.assert_allclose(dist.cdf(x), q, atol=1e-9)
        for name, function, values in [("pdf", dist.pdf, x), ("cdf", dist.cdf, x), ("ppf", dist.ppf, q)]:
            times = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                result = function(values)
                times.append(time.perf_counter() - start)
                assert np.all(np.isfinite(result)), f"nonfinite benchmark result: {name}"
            report["results"].append({
                "kind": dist.kind.name, "moments": moments, "operation": name,
                "construction_seconds": construction, "warm_batch_seconds": times,
            })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
