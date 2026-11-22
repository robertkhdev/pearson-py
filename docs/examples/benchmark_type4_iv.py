#!/usr/bin/env python3
"""Measure Type IV construction, evaluation, sampling, and independent accuracy.

Run from the repository root after installing the dev extra::

    python docs/examples/benchmark_type4_iv.py --output /tmp/type4-benchmark.json

References use mpmath theta-space integration and complex-gamma normalization.
They never call the production density/CDF/inverse, and reference failure raises.
Timings describe this machine and dependency environment, not a throughput promise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy.optimize import brentq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pearson_py.types.type4_general import Type4Spec, _shape_data  # noqa: E402


@dataclass(frozen=True)
class Case:
    name: str
    m: float
    nu: float
    alpha: float = 1.0
    lambda_: float = 0.0


class IndependentReference:
    """Integrate the analytic theta density at a fixed independent precision."""

    def __init__(self, case: Case, digits: int):
        self.case, self.digits = case, digits
        with mp.workdps(digits):
            m, nu = mp.mpf(str(case.m)), mp.mpf(str(case.nu))
            self.log_constant = (
                (2 * m - 2) * mp.log(2)
                + 2 * mp.re(mp.loggamma(m + 0.5j * nu))
                - mp.log(mp.pi)
                - mp.loggamma(2 * m - 1)
            )
            self.mode = mp.atan(-nu / (2 * m - 2))

    def _cdf_angle(self, angle):
        with mp.workdps(self.digits):
            m, nu = mp.mpf(str(self.case.m)), mp.mpf(str(self.case.nu))
            lower, upper = -mp.pi / 2, mp.mpf(angle)

            def density(theta):
                return mp.exp(self.log_constant + (2 * m - 2) * mp.log(mp.cos(theta)) - nu * theta)

            points = [lower] + ([self.mode] if lower < self.mode < upper else []) + [upper]
            return float(mp.quad(density, points))

    def cdf(self, point):
        with mp.workdps(self.digits):
            z = (mp.mpf(point) - mp.mpf(str(self.case.lambda_))) / mp.mpf(str(self.case.alpha))
            return self._cdf_angle(mp.atan(z))

    def ppf(self, probability):
        angle = brentq(
            lambda theta: self._cdf_angle(theta) - probability,
            -math.pi / 2 + 1e-12,
            math.pi / 2 - 1e-12,
            xtol=1e-13,
            rtol=1e-13,
        )
        return self.case.lambda_ + self.case.alpha * math.tan(angle)


def _median_time(function, repeats):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def run_case(case: Case, batch_size: int, repeats: int, digits: int):
    def construct():
        return Type4Spec(m=case.m, nu=case.nu, scale=case.alpha, loc=case.lambda_)

    def cold_construct():
        _shape_data.cache_clear()  # Timing only; never used by the reference.
        return construct()

    construction_cold = _median_time(cold_construct, repeats)
    construction_warm = _median_time(construct, repeats)
    law = cold_construct()
    first_ppf = _median_time(lambda: law.ppf(0.73), 1)
    points = case.lambda_ + case.alpha * np.linspace(-4, 4, batch_size)
    probabilities = np.linspace(0.02, 0.98, batch_size)
    timings = {
        "construction_cold": construction_cold,
        "construction_cached": construction_warm,
        "first_ppf": first_ppf,
        "scalar_pdf": _median_time(lambda: law.pdf(case.lambda_), repeats),
        "scalar_cdf": _median_time(lambda: law.cdf(case.lambda_), repeats),
        "scalar_ppf": _median_time(lambda: law.ppf(0.73), repeats),
        "batch_pdf": _median_time(lambda: law.pdf_vec(points), repeats),
        "batch_cdf": _median_time(lambda: law.cdf_vec(points), repeats),
        "batch_ppf": _median_time(lambda: law.ppf_vec(probabilities), repeats),
        "sample_100": _median_time(lambda: law.rvs(size=100, random_state=42), repeats),
    }
    reference = IndependentReference(case, digits)
    checks = []
    for probability in [0.1, 0.5, 0.9]:
        actual = law.ppf(probability)
        expected = reference.ppf(probability)
        checks.append(
            {
                "probability": probability,
                "quantile": actual,
                "independent_quantile": expected,
                "scaled_quantile_error": abs(actual - expected) / max(1.0, case.alpha),
                "independent_cdf_error": abs(reference.cdf(actual) - probability),
            }
        )
    return {"case": asdict(case), "seconds": timings, "independent_checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reference-dps", type=int, default=70)
    args = parser.parse_args()
    if args.batch_size < 1 or args.repeats < 1 or args.reference_dps < 40:
        parser.error("batch size/repeats must be positive and reference precision >= 40")
    cases = [Case("ordinary", 4, 2), Case("heavy-tail", 1.25, -2), Case("large-skew", 6, 256)]
    report = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mp.__version__,
            "platform": platform.platform(),
        },
        "source_sha256": hashlib.sha256(
            (REPO_ROOT / "pearson_py/types/type4_general.py").read_bytes()
        ).hexdigest(),
        "batch_size": args.batch_size,
        "repeats": args.repeats,
        "reference": {
            "method": "mpmath theta quadrature and complex-gamma normalizer",
            "digits": args.reference_dps,
        },
        "cases": [
            run_case(case, args.batch_size, args.repeats, args.reference_dps) for case in cases
        ],
    }
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
