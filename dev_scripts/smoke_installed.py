"""Exercise built-package behavior from outside the source checkout.

Run after installing a wheel: python /source/dev_scripts/smoke_installed.py
--forbid-source /source. This script never prepends the checkout to sys.path.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

import pearson_py
from pearson_py import PearsonType, from_moments, get_dist
from pearson_py.param_conversion import pearson_coefficients_from_stddev


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forbid-source", type=Path)
    args = parser.parse_args()
    package_path = Path(pearson_py.__file__).resolve()
    if args.forbid_source and package_path.is_relative_to(args.forbid_source.resolve()):
        raise AssertionError(f"smoke test imported source checkout: {package_path}")
    assert pearson_coefficients_from_stddev(7, 3, 0, 3) == {
        "a1": -1,
        "a0": 7,
        "b2": 0,
        "b1": 0,
        "b0": 9,
    }
    cases = [
        (PearsonType.NORMAL, {"loc": 0.0, "scale": 1.0}),
        (PearsonType.I, {"a": 2.0, "b": 5.0, "loc": -1.0, "scale": 3.0}),
        (PearsonType.II, {"m": 2.5, "a": 3.0}),
        (PearsonType.III, {"k": 4.0, "theta": 1.5, "loc": -2.0}),
        (PearsonType.IV, {"m": 4.0, "nu": 0.5, "loc": 0.25, "scale": 1.5}),
        (PearsonType.V, {"m": 6.0, "beta": 2.0, "loc": 0.25}),
        (PearsonType.VI, {"m": 3.0, "n": 6.0, "theta": 2.0, "loc": -1.0}),
        (PearsonType.VII, {"nu": 9.0, "loc": 0.25, "scale": 1.5}),
        (PearsonType.VIII, {"m": 0.75, "a": 2.0}),
        (PearsonType.IX, {"m": 0.5, "a": 2.0, "loc": 0.25}),
        (PearsonType.X, {"theta": 1.5, "loc": -0.5}),
        (PearsonType.XI, {"m": 5.0, "b": 7.0, "loc": 3.0}),
        (PearsonType.XII, {"m": 3.0, "n": 4.0, "lambda_": 0.5, "sigma": 2.0}),
    ]
    q = np.array([0.1, 0.5, 0.9])
    for kind, params in cases:
        dist = get_dist(kind, **params)
        assert dist.kind is kind
        x = dist.ppf(q)
        assert np.shape(x) == q.shape
        assert np.all(np.isfinite(x))
        assert np.all(np.asarray(dist.pdf(x)) >= 0)
        np.testing.assert_allclose(dist.cdf(x), q, atol=1e-9, err_msg=kind.name)
        lower, upper = dist.support()
        assert lower < upper
        assert dist.rvs(size=(2, 3), random_state=42).shape == (2, 3)
        assert len(dist.stats(moments="mvsk")) == 4
    normal = from_moments(0, 1, 0, 3)
    np.testing.assert_allclose(normal.stats(moments="mvsk"), [0, 1, 0, 0])
    np.testing.assert_allclose(normal.moment(4), 3)
    shifted = from_moments(2, 4, 0, 3)
    np.testing.assert_allclose(shifted.moment(4), 160)
    np.testing.assert_allclose(normal.logpdf(100), stats.norm.logpdf(100))
    np.testing.assert_allclose(normal.sf(10), stats.norm.sf(10), rtol=1e-12, atol=0)
    np.testing.assert_allclose(normal.isf(1e-20), stats.norm.isf(1e-20), rtol=1e-12)
    for skew, kurt in [(-1, 4.5), (-2, 9)]:
        np.testing.assert_allclose(from_moments(0, 1, skew, kurt).stats(moments="s"), skew)
    np.testing.assert_allclose(from_moments(0, 1, 0, 2.9999995).stats(moments="k") + 3, 2.9999995)
    lomax = get_dist(PearsonType.XI, m=5, b=7, loc=3)
    np.testing.assert_allclose(lomax.mean(), 4.75)
    np.testing.assert_allclose(lomax.cdf(5), stats.lomax.cdf(5, 5, loc=3, scale=7))
    assert (package_path.parent / "py.typed").is_file()
    assert not (package_path.parent / "tests").exists(), "wheel must exclude test package"
    print(
        f"installed smoke passed: {package_path}; "
        f"pearson_py={pearson_py.__version__}, numpy={np.__version__}, scipy={scipy.__version__}"
    )


if __name__ == "__main__":
    main()
