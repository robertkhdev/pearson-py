"""Common checks for adaptive quadrature in public probability methods."""

import math

from ..exceptions import ConvergenceError


def checked_quad(quad, function, lower, upper, *, context, epsabs, epsrel, limit=200):
    """Require successful termination and a finite, credible error estimate."""
    try:
        result = quad(
            function, lower, upper, epsabs=epsabs, epsrel=epsrel, limit=limit, full_output=True
        )
    except ConvergenceError:
        raise
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        raise ConvergenceError(f"{context} quadrature failed on [{lower}, {upper}]") from exc
    value, error = result[:2]
    # Allow a small margin for roundoff in the final error estimate. A
    # QUADPACK failure message still signals unsuccessful termination.
    allowed = max(epsabs, 5e-11 * abs(value))
    if (
        len(result) > 3
        or not math.isfinite(value)
        or not math.isfinite(error)
        or not 0 <= error <= allowed
    ):
        detail = (
            str(result[3])
            if len(result) > 3
            else f"value={value}, error={error}, allowed={allowed}"
        )
        raise ConvergenceError(f"{context} quadrature failed on [{lower}, {upper}]: {detail}")
    return value
