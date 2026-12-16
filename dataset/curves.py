"""
Curve arithmetic for the dataset generator: zero curves, par swap rates, a bootstrap from par
quotes, and the Svensson form the market anchors are stored in.

Times are ACT/365 years from the curve's date and zero rates are continuously compounded, as the
engine's `ZeroCurveConfig`. Swaps here pay annually with a short last period, both legs alike: the
convention par rates are quoted, bootstrapped and read back in, so a generated swap is struck at
par to within a few basis points of the engine's own schedule.
"""
import dataclasses
import math
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np


@dataclasses.dataclass(frozen=True)
class Curve:
    """Zero rates at pillar times, linear between pillars; beyond the last, the last pillar's
    instantaneous forward held flat, as the engine's `ZeroCurve`."""
    times: Tuple[float, ...]
    rates: Tuple[float, ...]

    def df(self, t):
        t = np.asarray(t, dtype=float)
        times, rates = np.asarray(self.times), np.asarray(self.rates)
        exponent = np.interp(t, times, rates) * t
        last = times[-1]
        if len(times) > 1 and np.any(t > last):
            slope = (rates[-1] - rates[-2]) / (last - times[-2])
            exponent = np.where(t > last, rates[-1] * last + (rates[-1] + slope * last) * (t - last), exponent)
        return np.exp(-exponent)

    def wire(self) -> dict:
        return {"times": [float(t) for t in self.times], "rates": [round(float(r), 10) for r in self.rates]}


def par_rate(discount: Curve, forward: Curve, start: float, end: float) -> float:
    """The fixed rate of a swap from `start` to `end` (years) worth zero, its floating leg
    forecast off `forward` and both legs discounted on `discount`."""
    if not end > start:
        raise ValueError(f"end {end} is not after start {start}")
    whole = int(math.floor(end - start + 1e-9))
    edges = start + np.arange(whole + 1, dtype=float)
    if end - edges[-1] > 0.02:
        edges = np.append(edges, end)
    else:
        edges[-1] = end                         # a roll date a few days off a whole year
    d, p = discount.df(edges[1:]), forward.df(edges)
    return float(np.sum(d * (p[:-1] / p[1:] - 1.0)) / np.sum(np.diff(edges) * d))


def bootstrap(quotes: Mapping[float, float], discount: Optional[Curve] = None) -> Curve:
    """The zero curve repricing par swaps `{years: rate}` (`par_rate`): a single curve, or with
    `discount` the forwarding curve of an index discounted on it. Tenors up to a year are one
    period; beyond, every whole year is a pillar, its par rate linear between the quotes."""
    if not quotes:
        raise ValueError("no par quotes")
    tenors = sorted(quotes)
    values = [quotes[t] for t in tenors]
    times = [t for t in tenors if t < 1.0]
    dfs = [1.0 / (1.0 + quotes[t] * t) for t in times]
    annuity = floating = 0.0
    previous = 1.0
    for k in range(1, max(1, int(round(tenors[-1]))) + 1):
        rate = float(np.interp(k, tenors, values))
        if discount is None:
            p = (1.0 - rate * annuity) / (1.0 + rate)
            annuity += p
        else:
            d = float(discount.df(k))
            annuity += d
            p = previous / (1.0 + (rate * annuity - floating) / d)
            floating += d * (previous / p - 1.0)
        if not p > 0.0:
            raise ValueError(f"the par quotes imply a non-positive discount factor at {k} years")
        times.append(float(k))
        dfs.append(p)
        previous = p
    return Curve(tuple(times), tuple(-math.log(p) / t for t, p in zip(times, dfs)))


def svensson_basis(t, tau1: float, tau2: float) -> np.ndarray:
    """`[T, 4]`: the loadings of Svensson's level, slope and two humps on the zero rate at `t`."""
    t = np.maximum(np.asarray(t, dtype=float), 1e-8)
    a, b = t / tau1, t / tau2
    slope = -np.expm1(-a) / a
    return np.stack([np.ones_like(t), slope, slope - np.exp(-a), -np.expm1(-b) / b - np.exp(-b)], axis=-1)


def svensson(parameters: Sequence[float], t) -> np.ndarray:
    """Zero rates at `t` from `(beta0, beta1, beta2, beta3, tau1, tau2)`."""
    return svensson_basis(t, parameters[4], parameters[5]) @ np.asarray(parameters[:4], dtype=float)


def fit_svensson(times, rates) -> Tuple[float, ...]:
    """The Svensson parameters closest to zero `rates` at `times` in least squares: the betas
    solved exactly on a grid of decay pairs, with a light ridge so that two similar decays do
    not give huge offsetting humps."""
    times, rates = np.asarray(times, dtype=float), np.asarray(rates, dtype=float)
    best = None
    for tau1 in np.geomspace(0.3, 5.0, 15):
        for tau2 in np.geomspace(2.0, 20.0, 15):
            if tau2 < 1.5 * tau1:
                continue
            x = svensson_basis(times, tau1, tau2)
            ridge = 1e-4 * np.diag([0.0, 1.0, 1.0, 1.0])
            beta = np.linalg.solve(x.T @ x + ridge, x.T @ rates)
            error = float(np.sum((x @ beta - rates) ** 2) + beta[1:] @ ridge[1:, 1:] @ beta[1:])
            if best is None or error < best[0]:
                best = (error, (*beta, tau1, tau2))
    return tuple(float(v) for v in best[1])
