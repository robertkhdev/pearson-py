#!/usr/bin/env python3
"""Compare warm Pearson operations on fixed reference inputs, including failed checks.

Run this file with the library under test installed, or set PYTHONPATH to its
source root. The JSON identifies the imported runtime and this driver by hash.
"""

import argparse
import hashlib
import json
import math
import platform
import statistics
import time
import warnings
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import scipy
from scipy import stats
from scipy.integrate import quad

import pearson_py as pp
from pearson_py import PearsonType as P

OPERATIONS = ("pdf", "logpdf", "cdf", "sf", "logcdf", "logsf", "ppf", "isf")
ATOL = 5e-11
RTOL = 5e-11


@dataclass(frozen=True)
class Case:
    kind: P
    args: tuple
    params: dict
    reference: object
    sample: tuple = ()
    reflected: bool = False

    @property
    def name(self):
        return self.kind.name + ("_reflected" if self.reflected else "")


def cases():
    """Each row specifies generator, named and reference parameters separately."""
    return [
        Case(P.NORMAL, (), {}, stats.norm(), (-math.sqrt(3), 0, 0, 0, 0, math.sqrt(3))),
        Case(P.I, (2, 3), dict(a=2, b=3), stats.beta(2, 3)),
        Case(
            P.II,
            (3.5, 2),
            dict(m=3.5, a=2),
            stats.beta(4.5, 4.5, loc=-2, scale=4),
            (-1, 0, 0, 0, 1),
        ),
        Case(
            P.III, (2,), dict(k=2, scale=0.5), stats.gamma(2, scale=0.5), (0, 0) + (1,) * 9 + (3,)
        ),
        Case(P.IV, (4, 1), dict(m=4, nu=1), None),
        Case(P.V, (6,), dict(m=6, scale=2), stats.invgamma(6, scale=2)),
        Case(P.VI, (3, 7), dict(m=3, n=7, scale=1.25), stats.betaprime(3, 7, scale=1.25)),
        Case(P.VII, (16,), dict(nu=16, scale=0.5), stats.t(16, scale=0.5), (-1, 0, 0, 0, 0, 0, 1)),
        Case(
            P.VIII,
            (0.5,),
            dict(m=0.5, scale=math.sqrt(4 / 3)),
            stats.beta(0.5, 0.5, loc=-math.sqrt(4 / 3), scale=2 * math.sqrt(4 / 3)),
            (-1, 0, 1),
        ),
        Case(P.IX, (0.5,), dict(m=0.5, scale=2), stats.beta(1, 0.5, loc=-2, scale=2)),
        Case(
            P.X,
            (1,),
            dict(theta=1),
            stats.expon(),
            (0,) * 35 + (1,) * 64 + (2,) * 15 + (4,) * 5 + (6,),
        ),
        Case(P.XI, (5,), dict(m=5, scale=2), stats.lomax(5, scale=2)),
        Case(P.XII, (3, 4), dict(m=3, n=4, scale=2), stats.beta(3, 4, loc=-2, scale=4)),
        Case(P.III, (), {}, stats.gamma(2, scale=0.5), (0, 0) + (1,) * 9 + (3,), True),
    ]


def type_iv_targets(size):
    """Independent tangent-coordinate normalization and integrated tails for m=4, nu=1."""

    def mass(lo, hi):
        value, error = quad(
            lambda t: math.exp(-t) * math.cos(t) ** 6, lo, hi, epsabs=1e-14, epsrel=1e-13
        )
        if not math.isfinite(error) or error > 1e-12:
            raise ArithmeticError("Unresolved Type IV reference")
        return value

    theta = np.linspace(-0.8, 0.65, size) if size else -0.27
    half_pi = math.pi / 2
    norm = mass(-half_pi, half_pi)
    x = np.tan(theta)
    pdf = np.exp(-theta) / (norm * (1 + x * x) ** 4)
    cdf = np.vectorize(lambda t: mass(-half_pi, t) / norm, otypes=[float])(theta)
    sf = np.vectorize(lambda t: mass(t, half_pi) / norm, otypes=[float])(theta)
    # Independent raw-moment recurrence in the unit coordinate.
    raw = [1.0, -1 / 6]
    for n in range(2, 5):
        raw.append(((n - 1) * raw[n - 2] - raw[n - 1]) / (7 - n))
    _, m, m2, m3, m4 = raw
    v = m2 - m * m
    skew = (m3 - 3 * m * m2 + 2 * m**3) / v**1.5
    kurt = (m4 - 4 * m * m3 + 6 * m * m * m2 - 3 * m**4) / v**2
    return (m, v, skew, kurt), x, pdf, cdf, sf


def targets(case, size):
    """Use the reference law to supply both inputs and expected answers."""
    if case.kind is P.IV:
        moments, x, pdf, cdf, sf = type_iv_targets(size)
    else:
        ref = case.reference
        m, v, s, k = ref.stats(moments="mvsk")
        x = ref.ppf(np.linspace(0.01, 0.99, size) if size else 0.37)
        pdf, cdf, sf = ref.pdf(x), ref.cdf(x), ref.sf(x)
        if case.reflected:
            m, s, x, cdf, sf = -m, -s, -x, sf, cdf
        moments = (m, v, s, k + 3)
    values = {
        "pdf": pdf,
        "cdf": cdf,
        "sf": sf,
        "logpdf": np.log(pdf),
        "logcdf": np.log(cdf),
        "logsf": np.log(sf),
    }
    work = {name: (x, y) for name, y in values.items()}
    work.update(ppf=(cdf, x), isf=(sf, x))
    if not size:
        work = {name: (float(a), float(b)) for name, (a, b) in work.items()}
    return tuple(map(float, moments)), work


def constructors(case, moments):
    if not case.reflected:
        generator = getattr(pp, "Normal" if case.kind is P.NORMAL else "Type" + case.name)
        affine = {k: v for k, v in case.params.items() if k in ("loc", "scale")}
        yield "generator", partial(generator, *case.args, **affine)
        yield "get_dist", partial(pp.get_dist, case.kind, **case.params)
    if case.kind not in (P.IX, P.XI, P.XII):
        yield "from_moments", partial(pp.from_moments, *moments)
    if case.sample:
        sample = np.asarray(case.sample, dtype=float) * (-1 if case.reflected else 1)
        yield "fit", partial(pp.fit, sample, convention="empirical")
        yield (
            "fit_with_diagnostics",
            partial(pp.fit_with_diagnostics, sample, convention="empirical"),
        )


def check(actual, expected):
    observed = np.asarray(actual, dtype=float)
    target = np.asarray(expected, dtype=float)
    if (
        observed.shape != target.shape
        or not np.isfinite(observed).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Shape mismatch or nonfinite value")
    delta = np.abs(observed - target)
    error = float(np.max(delta))
    if np.any(delta > ATOL + RTOL * np.abs(target)):
        raise ValueError(f"Accuracy budget exceeded, max absolute error {error:.8g}")
    return error


def measure(call, validate, repeats, loops):
    """One checked warm-up, then repeated timings with validation outside the timer."""
    error = validate(call())
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        for _ in range(loops):
            output = call()
        times.append((time.perf_counter_ns() - start) / loops)
        error = max(error, validate(output))
    return dict(
        status="passed",
        max_abs_error=error,
        ns_per_call=times,
        median_ns=statistics.median(times),
        calls_per_repeat=loops,
    )


def benchmark(case, size, repeats, scalar_loops):
    moments, scalar = targets(case, 0)
    _, array = targets(case, size)
    signature = hashlib.sha256()
    for work in (scalar, array):
        for name in OPERATIONS:
            for values in work[name]:
                signature.update(np.asarray(values, dtype="<f8").tobytes())

    def validate_law(result):
        law = result.distribution if isinstance(result, pp.FitResult) else result
        if law.kind is not case.kind:
            raise ValueError(f"Unexpected family {law.kind}")
        m, v, s, k = law.stats("mvsk")
        return check((m, v, s, k + 3), moments)

    for route, make in constructors(case, moments):
        shared = dict(case=case.name, constructor=route, grid_sha256=signature.hexdigest())
        row = dict(**shared, operation="construct", mode="construction", size=1)
        try:
            result = make()
            law = result.distribution if isinstance(result, pp.FitResult) else result
            row.update(measure(make, validate_law, repeats, 1))
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            law = None
        yield row
        for mode, work, loops in [("scalar", scalar, scalar_loops), ("array", array, 1)]:
            for operation in OPERATIONS:
                arg, expected = work[operation]
                row = dict(**shared, operation=operation, mode=mode, size=int(np.size(arg)))
                try:
                    if law is None:
                        raise ValueError("Construction failed")
                    row.update(
                        measure(
                            partial(getattr(law, operation), arg),
                            partial(check, expected=expected),
                            repeats,
                            loops,
                        )
                    )
                except Exception as exc:
                    row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                yield row


def run(args):
    runtime = Path(pp.__file__).resolve().parent
    hashes = {
        p.relative_to(runtime).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(runtime.rglob("*.py"))
        if "tests" not in p.relative_to(runtime).parts
    }
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for case in cases():
            if args.case and case.name not in args.case:
                continue
            size = min(args.size, args.iv_size) if case.kind is P.IV else args.size
            try:
                rows.extend(benchmark(case, size, args.repeats, args.scalar_loops))
            except Exception as exc:
                rows.append(
                    dict(
                        case=case.name,
                        status="failed",
                        operation="reference",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
    return dict(
        schema_version=2,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        platform=platform.platform(),
        pearson_py=pp.__version__,
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        runtime_sha256=hashes,
        atol=ATOL,
        rtol=RTOL,
        size=args.size,
        iv_size=args.iv_size,
        repeats=args.repeats,
        scalar_loops=args.scalar_loops,
        results=rows,
        failures=sum(row["status"] != "passed" for row in rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument(
        "--iv-size", type=int, default=32, help="Maximum grid size for integrated Type IV"
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--scalar-loops", type=int, default=10)
    parser.add_argument("--case", action="append", choices=[c.name for c in cases()])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.size, args.iv_size, args.repeats, args.scalar_loops) < 1:
        parser.error("sizes, repeats and scalar loops must be positive")
    report = run(args)
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
