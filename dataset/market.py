"""
Synthetic market data: today's curves, FX spots and swaption volatilities, and the daily history
behind them, reproducible from a seed.

**One model for everything.** Each currency's zero curve is its anchor (a Svensson curve fitted to
the reference day's swap rates) plus three principal components (level, slope, curvature); each FX
spot is its anchor times the exponential of one factor. The 15 factors revert to the anchor, and
their daily moves have the volatility, correlation, clustering (GARCH) and fat tails (Student t)
measured on eleven years of real curves (`reference()["dynamics"]`). An index curve is the
discount curve plus the anchor's basis, constant in time.

**Today.** `state="base"` is the reference day's market. `state="random"` draws today's factors
from their long-run distribution, and the volatility surface's level and short end from their
spread over ORE's example dates: another plausible market (normal, flat, inverted; calm or
volatile). A draw that fails `market_problems` is drawn again.

**History.** Simulated backwards from today, so it ends exactly on today's market. (A stationary
mean-reverting Gaussian process has the same law in both directions of time.) The same history
gives the rate an old swap was struck at, its past fixings and the market-risk scenarios, so they
agree with one another.

**Volatilities are at the money.** The engine reads one normal volatility per expiry and swap tenor
whatever the strike (`engine.market_data.market.SwaptionVolSurface`), so no smile is generated.
"""
import dataclasses
import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import ORE

from dataset import CURRENCIES, reference
from dataset.curves import Curve, svensson
from engine.instruments.schedules import SWAP_CALENDAR
from engine.market_data.market import index_name

#: The curves' pillar times (years) and the reset tenors (months) of the index curves. A pillar is a
#: date, so a whole number of days: ORE quotes a curve by date, and takes the same curve. The last lies
#: past every trade's last payment (about 50 years), where ORE's simulation market and today's market
#: continue a curve by different rules.
PILLARS = (0.0, 91 / 365, 182 / 365, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 40.0, 60.0)
INDEX_TENORS = (1, 3, 6, 12)
STATES = ("base", "random")
#: A simulated forward rate outside these bounds is no plausible market.
FORWARD_BOUNDS = (-0.02, 0.15)
MAX_DRAWS = 1000
#: Days simulated and discarded, so the volatility starts from its own long-run distribution.
BURN_IN_DAYS = 250


def ore_date(iso: str) -> ORE.Date:
    return ORE.DateParser.parseISO(iso)


def iso(date: ORE.Date) -> str:
    return f"{date.year():04d}-{int(date.month()):02d}-{date.dayOfMonth():02d}"


def business_days(asof: ORE.Date, count: int) -> np.ndarray:
    """Serial numbers of the `count` TARGET business days ending on `asof`, oldest first."""
    if not SWAP_CALENDAR.isBusinessDay(asof):
        raise ValueError(f"the as-of date {iso(asof)} is not a TARGET business day")
    serials, date = [], asof
    while len(serials) < count:
        serials.append(date.serialNumber())
        date = SWAP_CALENDAR.advance(date, -1, ORE.Days)
    return np.asarray(serials[::-1])


@dataclasses.dataclass
class SyntheticMarket:
    """A market on `dates[-1]` and its history. `factors` is `[day, factor]`, the deviations from
    the anchor, in the order of `reference()["dynamics"]["factors"]`."""
    asof: str
    state: str
    seed: int
    dates: np.ndarray
    factors: np.ndarray
    volatilities: Dict[str, np.ndarray]

    def __post_init__(self):
        ref = reference()
        names = ref["dynamics"]["factors"]
        times = np.asarray(PILLARS)
        self._anchor, self._loadings, self._columns, self._cache = {}, {}, {}, {}
        for ccy in CURRENCIES:
            curve, moves = ref["curves"][ccy], ref["dynamics"]["curves"][ccy]
            discount = svensson(curve["discount"], times)
            self._anchor[ccy, None] = discount
            for months in INDEX_TENORS:
                own = curve["index"].get(str(months))
                self._anchor[ccy, months] = discount if own is None else svensson(own, times)
            self._loadings[ccy] = np.stack([np.interp(times, moves["tenors"], row) for row in moves["loadings"]])
            self._columns[ccy] = [i for i, n in enumerate(names) if n.startswith(ccy + ":")]
        self._fx = {n[3:]: i for i, n in enumerate(names) if n.startswith("FX:")}

    def rates(self, currency: str, index_months: Optional[int] = None, days=slice(None)) -> np.ndarray:
        """`[days, pillars]` zero rates of the discount curve, or of an index curve."""
        return (self._anchor[currency, index_months]
                + self.factors[days][..., self._columns[currency]] @ self._loadings[currency])

    def curve(self, currency: str, index_months: Optional[int] = None, day: int = -1) -> Curve:
        key = (currency, index_months, day % len(self.dates))
        if key not in self._cache:
            self._cache[key] = Curve(PILLARS, tuple(self.rates(currency, index_months, key[2]).tolist()))
        return self._cache[key]

    def fx_spots(self, day: int = -1) -> Dict[str, float]:
        """USD per unit of each other currency, keyed `EURUSD`."""
        spots = reference()["fx_spots"]
        return {pair: spots[pair] * math.exp(self.factors[day, i]) for pair, i in self._fx.items()}

    def day_index(self, serial: int) -> int:
        """The last day of the history on or before the date `serial`."""
        i = int(np.searchsorted(self.dates, serial, side="right")) - 1
        if i < 0:
            raise ValueError(f"the history starts after the date {serial}")
        return i

    def fixing(self, currency: str, index_months: int, serial: int) -> float:
        """The index's fixing on a past date: the simple rate over its tenor on that day's curve."""
        tau = index_months / 12.0
        return (1.0 / float(self.curve(currency, index_months, self.day_index(serial)).df(tau)) - 1.0) / tau

    def wire(self, currencies: Sequence[str] = CURRENCIES) -> dict:
        """Today's market in the run request's format."""
        ref = reference()["swaption_volatility"]
        spots = self.fx_spots()
        return {"asof": self.asof,
                "currencies": {c: {"discount_curve": self.curve(c).wire(),
                                   "index_curves": {index_name(c, m): self.curve(c, m).wire() for m in INDEX_TENORS},
                                   "swaption_vols": {"option_tenors": ref["option_tenors"],
                                                     "swap_tenors": ref["swap_tenors"],
                                                     "vols": np.round(self.volatilities[c], 6).tolist()}}
                               for c in currencies},
                "fx_spots": {f"{c}USD": round(spots[f"{c}USD"], 8) for c in currencies if c != "USD"}}


def market_problems(market: SyntheticMarket) -> List[str]:
    """Why today's market is not one to price on: a one-year forward outside `FORWARD_BOUNDS`
    (discount factors may then rise only as fast as a slightly negative rate makes them), or a
    swap tenor's total variance falling with expiry, which no model volatility fits."""
    problems = []
    grid = np.arange(0.0, PILLARS[-1] + 1.0)
    expiries = np.array([_years(t) for t in reference()["swaption_volatility"]["option_tenors"]])
    for ccy in CURRENCIES:
        for months in (None, *INDEX_TENORS):
            forwards = -np.diff(np.log(market.curve(ccy, months).df(grid)))
            if forwards.min() < FORWARD_BOUNDS[0] or forwards.max() > FORWARD_BOUNDS[1]:
                name = "discount" if months is None else index_name(ccy, months)
                problems.append(f"{ccy} {name}: one-year forwards from {forwards.min():.2%} to {forwards.max():.2%}")
        variance = market.volatilities[ccy] ** 2 * expiries[:, None]
        if np.any(np.diff(variance, axis=0) <= 0.0):
            problems.append(f"{ccy}: the swaption variance falls with expiry")
    return problems


def _years(tenor: str) -> float:
    return int(tenor[:-1]) / (12.0 if tenor[-1] == "M" else 1.0)


def _volatilities(rng, state: str) -> Dict[str, np.ndarray]:
    ref = reference()["swaption_volatility"]
    expiries = np.array([_years(t) for t in ref["option_tenors"]])
    # One at the first expiry, falling to zero at five years, linear in the log of the expiry.
    short = np.clip(np.log(5.0 / expiries) / np.log(5.0 / expiries[0]), 0.0, 1.0)
    out = {}
    for ccy in CURRENCIES:
        grid = np.asarray(ref["atm_normal"][ccy])
        if state == "random":
            level, tilt = rng.standard_normal(2) * (ref["level_sd"], ref["short_sd"])
            grid = grid * np.exp(level + tilt * short)[:, None]
        out[ccy] = grid
    return out


def simulate(asof: str, seed: int = 0, state: str = "base", days: int = 1) -> SyntheticMarket:
    """Today's market on `asof` and its history over `days` business days, today included."""
    if state not in STATES:
        raise ValueError(f"state must be one of {STATES}; got {state!r}")
    dynamics = reference()["dynamics"]
    daily, speed = np.asarray(dynamics["daily_volatility"]), np.asarray(dynamics["mean_reversion_per_day"])
    correlation = np.asarray(dynamics["correlation"])
    dates = business_days(ore_date(asof), days)
    today_rng, history_rng = (np.random.default_rng([seed, k]) for k in (0, 1))
    # The long-run covariance of mean-reverting factors driven by these correlated moves.
    spread = np.linalg.cholesky(correlation * np.outer(daily, daily) / np.add.outer(speed, speed))
    for _ in range(MAX_DRAWS):
        today = spread @ today_rng.standard_normal(len(daily)) if state == "random" else np.zeros(len(daily))
        market = SyntheticMarket(asof, state, seed, dates[-1:], today[None], _volatilities(today_rng, state))
        problems = market_problems(market)
        if not problems:
            break
        if state == "base":
            raise ValueError(f"the reference market is not plausible: {problems}")
    else:
        raise ValueError(f"no plausible market in {MAX_DRAWS} draws; the last: {problems}")
    if days == 1:
        return market
    moves = _daily_moves(history_rng, days - 1, correlation) * daily
    factors = np.empty((days, len(daily)))
    factors[-1] = today
    for i in range(days - 2, -1, -1):
        factors[i] = factors[i + 1] * (1.0 - speed) + moves[i]
    return SyntheticMarket(asof, state, seed, dates, factors, market.volatilities)


def _daily_moves(rng, days: int, correlation: np.ndarray) -> np.ndarray:
    """`[days, factors]` correlated moves of unit long-run variance: each factor's variance a
    GARCH(1,1), the innovations Student t with one chi-square per day, so a wild day is wild in
    every market."""
    garch = reference()["dynamics"]["garch"]
    alpha, beta, dof = garch["alpha"], garch["beta"], garch["student_t_dof"]
    total = days + BURN_IN_DAYS
    normals = rng.standard_normal((total, len(correlation))) @ np.linalg.cholesky(correlation).T
    innovations = normals * np.sqrt((dof - 2.0) / rng.chisquare(dof, size=(total, 1)))
    variance, moves = np.ones(len(correlation)), np.empty_like(innovations)
    for t in range(total):
        moves[t] = np.sqrt(variance) * innovations[t]
        variance = (1.0 - alpha - beta) + alpha * moves[t] ** 2 + beta * variance
    return moves[BURN_IN_DAYS:]
