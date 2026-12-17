"""
`engine.models.normal`: an increment of the normal distribution function keeps its relative
precision however small it is, where subtracting two values of the function does not.
"""
from decimal import Decimal, getcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm

from engine.models.normal import cdf_increment

X = np.array([-6.0, -2.5, -1.0, -1e-3, 0.0, 0.4, 1.7, 5.0])


def _exact(x: float, h: float) -> float:
    """The density's integral over [x, x + h] by its Taylor series at x, in 50 digits."""
    getcontext().prec = 50
    x, h = Decimal(x), Decimal(h)
    pi = Decimal("3.14159265358979323846264338327950288419716939937510")
    density = (-x * x / 2).exp() / (2 * pi).sqrt()
    # phi^(n+1) = -(x phi^(n) + n phi^(n-1))
    before, derivative, term, total = Decimal(0), density, h, Decimal(0)
    for n in range(60):
        total += derivative * term
        before, derivative = derivative, -(x * derivative + n * before)
        term = term * h / (n + 2)
    return float(total)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("h", [1e-12, 1e-5, 0.03, 0.2499, 0.25, 0.9, -1e-5, -0.2, -0.6])
def test_the_increment_keeps_its_relative_precision(h, dtype):
    got = cdf_increment(jnp.asarray(X, dtype=dtype), jnp.asarray(h, dtype=dtype))
    assert got.dtype == dtype
    expected = [_exact(float(x), float(dtype(h))) for x in np.asarray(X, dtype=dtype)]
    eps = float(jnp.finfo(dtype).eps)
    np.testing.assert_allclose(np.asarray(got), expected, rtol=0, atol=4 * eps * min(1.0, 10.0 * abs(h)))
    if abs(h) < 0.25:
        near = np.abs(X) <= 3.0  # five points resolve the far tail's steeper density to 3e-12
        np.testing.assert_allclose(np.asarray(got)[near], np.asarray(expected)[near], rtol=60 * eps)


def test_a_wide_increment_is_the_difference():
    assert float(cdf_increment(-1.0, 30.0)) == pytest.approx(1.0 - norm.cdf(-1.0), rel=1e-15)


def test_it_broadcasts_and_differentiates():
    x, h = jnp.asarray([[0.1], [0.5]]), jnp.asarray([0.01, 0.2, 2.0])
    assert cdf_increment(x, h).shape == (2, 3)
    slope = jax.grad(lambda h: cdf_increment(0.3, h))
    for width in (0.01, 0.2, 2.0):
        assert float(slope(width)) == pytest.approx(norm.pdf(0.3 + width), rel=1e-13)
