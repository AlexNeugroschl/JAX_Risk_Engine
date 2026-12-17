"""
The root solver of every calibration and exercise boundary (decision A-21): each
bucket of the LGM bootstrap (`engine.calibration.lgm`, ORE's `LgmBuilder`) and each
exercise boundary, the LGM helpers' y* (`engine.calibration.lgm`) and Jamshidian's x*
(`engine.pricing.jamshidian`).

A problem is `f(x, params)`, monotone in `x` and elementwise over a batch (element i of the
result depends on element i of `x` only: paths, dates). Two solvers, chosen by name:

  * `"Newton"`, the default: Newton's method safeguarded by bisection (`rtsafe`, Numerical Recipes
    section 9.4). Each step evaluates f and its derivative (`jax.jvp`) and narrows the bracket to
    the side of the root f's sign shows. It takes the Newton step where that stays inside the
    bracket and at least halves the step before last, a bisection step otherwise (a zero or
    non-finite derivative included), so it always converges; started near the root (`start`) it
    does in a few steps. It stops when every element has converged (`step_tolerance`), at
    `MAX_STEPS` at the latest.
  * `"Bisection"`: the reference. It halves the bracket `MAX_STEPS` times.

Why Newton stops on convergence and not after a fixed number of steps: how many steps a root needs
depends on the market and the trade, so a count measured on some markets is too small on others, and
the calibration is then refused for no reason (I-131). ORE's solvers stop on convergence too.

Brackets. A bounded problem gives its bracket (`bracket=(lo, hi)`): a root beyond an end is that
end, as both solvers converge to it (a bootstrap bucket's ceiling and floor). An unbounded one
gives a starting window `[-window, window]`, which is widened, side by side, to `WIDENING` times
itself until it holds the sign change: all the candidates are evaluated at once (one vectorized
evaluation, not a loop), and each side takes the first that holds the root. A root beyond the
last candidate is taken there, as a bounded problem's.

Derivatives. A root is computed on `params` with their tangents stopped and has none itself
(`solve`). Where a price depends on the root and is not stationary in it, `implicit_root`
gives the root its derivative by the implicit function theorem (`elementwise_root_tangent`,
which a calibration's buckets share). The ORE helper's price is stationary in its y*, so its
first derivatives with y* held fixed are exact; its second need y*'s.
"""
from typing import Callable, Optional, Tuple

import jax
import jax.numpy as jnp

#: The solvers, the default first (decision A-21).
SOLVERS = ("Newton", "Bisection")
DEFAULT_SOLVER = SOLVERS[0]

#: The multiples of an unbounded problem's starting window its bracket can be widened to:
#: s_0 = 1 and s_{k+1} = 2 s_k^2, which reaches 2^63 in six steps.
WIDENING = (1.0, 2.0, 8.0, 128.0, 32768.0, 2.0 ** 31, 2.0 ** 63)

#: The steps of a bisection, and the most Newton takes: each halves the bracket, so this many
#: reach float64's resolution from any starting window a problem here has.
MAX_STEPS = 100


def step_tolerance(dtype) -> float:
    """The relative size of the Newton step after which a root is at its rounding: a step of size d
    leaves an error of order d^2, so one of eps^(2/3) leaves eps^(4/3), below what `dtype` resolves."""
    return float(jnp.finfo(dtype).eps) ** (2.0 / 3.0)


def check_solver(solver: str, field: str = "solver") -> None:
    """Refuse a solver that is not one of `SOLVERS`, naming the setting."""
    if solver not in SOLVERS:
        raise ValueError(f"{field} must be one of {SOLVERS}; got {solver!r}")


def solve(f: Callable, params, start: jax.Array, *, solver: str, increasing: bool,
          bracket: Optional[Tuple[float, float]] = None, window: Optional[float] = None) -> jax.Array:
    """The root of `x -> f(x, params)` over `start`'s shape, in its dtype, with no derivative.

    `start` is Newton's first point (any finite value; it is moved into the bracket);
    bisection reads only its shape and dtype. `increasing` says how f is monotone. Give either
    `bracket` (bounded) or `window` (unbounded, widened; see the module docstring)."""
    if (bracket is None) == (window is None):
        raise ValueError("give either a bracket or a window")
    check_solver(solver)
    params, start = jax.lax.stop_gradient((params, start))
    g = lambda x: f(x, params)  # noqa: E731
    dtype, shape = start.dtype, start.shape
    edge = lambda value: jnp.broadcast_to(jnp.asarray(value, dtype=dtype), shape)  # noqa: E731
    lo, hi = (edge(bracket[0]), edge(bracket[1])) if bracket is not None else (edge(-window), edge(window))
    scale = window if window is not None else bracket[1] - bracket[0]
    if window is not None:
        lo, hi = _widen(g, lo, hi, increasing)

    if solver == "Bisection":
        root = _bisect(g, lo, hi, increasing)
    else:
        x = jnp.where(jnp.isfinite(start), jnp.clip(start, lo, hi), 0.5 * (lo + hi))
        root = _newton(g, x, lo, hi, increasing, scale)
    return jax.lax.stop_gradient(root)


def implicit_root(f: Callable, params, start: jax.Array, **options) -> jax.Array:
    """`solve(f, params, start, **options)` with the root's derivative in `params`: at the
    root of f(x, p) = 0, dx = -(df/dp . dp) / (df/dx). The rule is itself differentiable, so
    second derivatives (Gamma) are right too. df/dx is f's directional derivative along ones,
    exact because each element depends on its own inputs only; it is taken forward, so the rule
    holds no reverse pass to transpose when a derivative of it is taken (a root nested in another
    root's problem, an LGM helper's y* in a calibration bucket, differentiated twice: the reverse
    pass multiplied the program at each order). `params` must be an explicit argument:
    `jax.custom_jvp` attaches tangents to its arguments, not to a closure's tracers."""

    @jax.custom_jvp
    def root(p, x0):
        return solve(f, p, x0, **options)

    @root.defjvp
    def root_jvp(primals, tangents):
        (p, x0), (p_dot, _) = primals, tangents
        x = root(p, x0)
        return x, elementwise_root_tangent(f, x, p, p_dot)

    return root(params, start)


def elementwise_root_tangent(f: Callable, x, params, params_dot):
    """The tangent of the roots `x` of `f(x, params) = 0` when `params` move by `params_dot`, by
    the implicit function theorem: `-(df/dp . dp) / (df/dx)`, for a problem elementwise in `x`
    (element i of `f` reads element i of `x` alone), so df/dx is f's directional derivative along
    ones, exact. Both derivatives are forward, so the tangent holds no reverse pass to transpose
    when a derivative of it is taken; it is itself differentiable, so second derivatives are
    right too. The rule of `implicit_root`, and of a calibration's buckets
    (`engine.calibration.lgm.calibrated_values`, each helper's equation a root in its own zeta)."""
    _, df_dx = jax.jvp(lambda y: f(y, params), (x,), (jnp.ones_like(x),))
    _, df = jax.jvp(lambda q: f(x, q), (params,), (params_dot,))
    return -df / df_dx


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------
def _above(value, increasing: bool):
    """Whether the root is above a point where f takes `value` (False where it is NaN)."""
    return value < 0.0 if increasing else value > 0.0


def _below(value, increasing: bool):
    """Whether the root is below a point where f takes `value` (False where it is NaN)."""
    return value > 0.0 if increasing else value < 0.0


def _widen(g, lo, hi, increasing: bool):
    """`(lo, hi)`, each end moved out to the first of `WIDENING` times itself at which the root is
    no longer beyond it (the last if none)."""
    multiples = jnp.asarray(WIDENING, dtype=lo.dtype).reshape((-1,) + (1,) * lo.ndim)
    k = len(WIDENING)
    # Both sides in one evaluation: f is traced once into the program, not once per side.
    candidates = jnp.concatenate([multiples * lo, multiples * hi])
    values = jax.vmap(g)(candidates)

    def side(candidates, values, beyond):
        held = ~beyond(values, increasing)
        first = jnp.argmax(held.at[-1].set(True), axis=0)[None]
        return jnp.take_along_axis(candidates, first, axis=0)[0]

    return side(candidates[:k], values[:k], _below), side(candidates[k:], values[k:], _above)


def _bisect(g, lo, hi, increasing: bool):
    def halve(bounds, _):
        a, b = bounds
        mid = 0.5 * (a + b)
        up = _above(g(mid), increasing)
        return (jnp.where(up, mid, a), jnp.where(up, b, mid)), None

    (a, b), _ = jax.lax.scan(halve, (lo, hi), None, length=MAX_STEPS)
    return 0.5 * (a + b)


def _newton(g, x, lo, hi, increasing: bool, scale: float):
    """The root in the bracket `[lo, hi]`, from `x`.

    An element has converged once its Newton step is within `step_tolerance` of its own size, or of
    the problem's `scale` (the bracket's width, or the starting window) where x is smaller; it takes
    that step and is left alone while others go on. At the root the step is rounding and can fall
    just outside the bracket, since XLA may compute f twice, rounded differently (once for the
    bracket, once for the step: seen on the CPU in float32 on a batch of 128 paths): it is clipped to
    the bracket, never replaced by a bisection step, which would throw the root away."""
    tolerance = step_tolerance(x.dtype)

    def unfinished(state):
        return (state[-1] < MAX_STEPS) & ~jnp.all(state[-2])

    def step(state):
        x, a, b, last, before_last, converged, count = state
        value, slope = jax.jvp(g, (x,), (jnp.ones_like(x),))
        up = _above(value, increasing)
        a, b = jnp.where(up, x, a), jnp.where(up, b, x)
        newton = x - value / slope
        size = jnp.abs(newton - x)          # NaN where the step is not finite: every test below is False
        accepted = (newton >= a) & (newton <= b) & (size <= 0.5 * before_last)
        close = size <= tolerance * jnp.maximum(scale, jnp.abs(x))
        moved = jnp.where(close, jnp.clip(newton, a, b), jnp.where(accepted, newton, 0.5 * (a + b)))
        moved = jnp.where(converged, x, moved)
        return moved, a, b, jnp.abs(moved - x), last, converged | close, count + 1

    width = hi - lo
    return jax.lax.while_loop(unfinished, step, (x, lo, hi, width, width, jnp.zeros(x.shape, dtype=bool), 0))[0]
