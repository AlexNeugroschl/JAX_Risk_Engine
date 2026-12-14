"""
Today's market for a dataset: zero curves bootstrapped from par swap rates, swaption
volatilities, FX spots, in the run request's wire format (`engine.api.requests.MarketSchema`).

**Curves from swap repository trades.** A day's newly executed spot-starting swaps are at par
when traded, so the median fixed rate of each currency's swaps at a standard tenor is that
tenor's par rate. Overnight index swaps give the discount curve; fixed-float swaps of an Ibor
index give that index's forwarding curve over it. The bootstrap is deliberately simple: annual
fixed and floating periods with year fractions of 1 (a short tenor is one period of its own
length), so the curves are approximate in their conventions (a few basis points, not a
reconciliation with a dealer's curve). The engine reads continuously compounded zero rates at
the short tenors quoted and every whole year to the longest, linear between them.

**Index curves.** The engine forecasts each floating leg off a generic index of its reset tenor,
`<CCY>-SIMINDEX-<n>M`, n in 1, 3, 6, 12. Compounded overnight swaps are booked on the 12M index,
whose curve is therefore the overnight discount curve; an Ibor tenor without quotes reads the
discount curve too (the build reports which curves are copies).

**Swaption volatilities.** No public source publishes them. `default_vol_surface` is an
illustrative ATM normal surface, a hump in expiry over a level per currency, and the build's
default. On request (`vols="scaled"`), `implied_atm_vols` backs ATM normal volatilities out of
the swaption trades' premiums (`premium = notional * annuity * sigma * sqrt(T / 2 pi)` at the
money) and the build scales the default surface to their median ratio. Read those with care: the
reports say neither payer nor receiver, so an ATM straddle (two options, twice the premium)
cannot be told from a single option; on 2026-12-11 the USD median came out at about twice a
plausible level, as if most premiums were straddles'.
"""
import dataclasses
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

#: The tenors a par quote is gathered at, in years.
STANDARD_TENORS = (1 / 12, 3 / 12, 6 / 12, 9 / 12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 40, 50)
#: A trade's length must be within this of a standard tenor, in years (about a week below one
#: year, about two weeks above: roll conventions move maturities by a few days).
TENOR_TOLERANCE = (7 / 365.25, 15 / 365.25)
#: A swap is spot-starting if it starts within this many days of its execution.
SPOT_START_DAYS = 7
#: The fewest trades a par quote is the median of, and the fewest quoted tenors a curve needs.
MIN_TRADES_PER_TENOR = 3
MIN_TENORS = 3

INDEX_TENORS_MONTHS = (1, 3, 6, 12)
OPTION_TENORS = ("1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y")
SWAP_TENORS = ("1Y", "2Y", "5Y", "10Y", "15Y", "20Y", "30Y")
#: ATM normal volatility level of the illustrative surface, by currency (decimal; 0.0090 = 90bp).
VOL_LEVEL = {"USD": 0.0095, "EUR": 0.0080, "GBP": 0.0095, "JPY": 0.0050, "AUD": 0.0095, "CAD": 0.0090,
             "CHF": 0.0060, "SEK": 0.0085, "NOK": 0.0090, "NZD": 0.0095}
DEFAULT_VOL_LEVEL = 0.0090
#: An implied volatility outside this range is a reporting error (a premium in another unit).
IMPLIED_VOL_RANGE = (0.001, 0.05)
#: A swaption is at the money if its strike is within this of the forward swap rate.
ATM_BAND = 0.0010


def _years(tenor: str) -> float:
    count, unit = int(tenor[:-1]), tenor[-1]
    return count / 12.0 if unit == "M" else float(count)


@dataclasses.dataclass(frozen=True)
class Curve:
    """Continuously compounded zero rates at pillar times (years), linear between pillars and
    flat outside them."""
    times: Tuple[float, ...]
    rates: Tuple[float, ...]

    def zero(self, t):
        return np.interp(t, self.times, self.rates)

    def df(self, t):
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero(t) * t)

    def shifted(self, spread: float) -> "Curve":
        return Curve(self.times, tuple(r + spread for r in self.rates))

    def wire(self) -> dict:
        return {"times": [round(t, 10) for t in self.times], "rates": [round(r, 10) for r in self.rates]}

    @classmethod
    def from_wire(cls, data: Mapping) -> "Curve":
        return cls(tuple(float(t) for t in data["times"]), tuple(float(r) for r in data["rates"]))


def _with_origin(times: List[float], dfs: List[float]) -> Curve:
    rates = [-math.log(d) / t for t, d in zip(times, dfs)]
    return Curve(tuple([0.0] + times), tuple([rates[0]] + rates))


def _par_at(quotes: Mapping[float, float], t: float) -> float:
    tenors = sorted(quotes)
    return float(np.interp(t, tenors, [quotes[k] for k in tenors]))


def bootstrap(quotes: Mapping[float, float], discount: Optional[Curve] = None) -> Curve:
    """The zero curve that reprices par swaps `{tenor_years: par_rate}`.

    Without `discount`, a single curve (overnight swaps: discounting and forecasting on one
    curve). With it, the forwarding curve of an index whose swaps are discounted on `discount`.
    A tenor up to a year is one period of its own length; longer ones pay annually, the par rate
    at each whole year read off the quotes, linear between them."""
    if not quotes:
        raise ValueError("no par quotes")
    tenors = sorted(quotes)
    short = [t for t in tenors if t <= 1.0]
    times, dfs = [], []
    for t in short:
        times.append(t)
        dfs.append(1.0 / (1.0 + quotes[t] * t))
    last = int(math.ceil(tenors[-1])) if tenors[-1] > 1.0 else 1
    proj = {0: 1.0}
    if last > 1 or 1.0 not in short:
        annuity, floating = 0.0, 0.0
        for k in range(1, last + 1):
            rate = _par_at(quotes, float(k))
            if discount is None:
                d = (1.0 - rate * annuity) / (1.0 + rate)
                proj[k] = d
                annuity += d
            else:
                d = float(discount.df(float(k)))
                annuity += d
                proj[k] = proj[k - 1] / (1.0 + (rate * annuity - floating) / d)
                floating += d * (proj[k - 1] / proj[k] - 1.0)
            if not proj[k] > 0.0:
                raise ValueError(f"the par quotes imply a non-positive discount factor at {k}y: {dict(quotes)}")
        # Every whole year is a pillar, not only the quoted ones, so the curve's own
        # interpolation reproduces the discount factors the later quotes were solved with.
        for k in range(1 if 1.0 not in short else 2, last + 1):
            times.append(float(k))
            dfs.append(proj[k])
    order = np.argsort(times)
    return _with_origin([times[i] for i in order], [dfs[i] for i in order])


def par_rate(discount: Curve, forward: Curve, start: float, end: float) -> Tuple[float, float]:
    """`(forward par rate, annuity)` of a swap from `start` to `end` (years), annual periods
    from the start with a short last one, floating forecast off `forward`, both discounted on
    `discount` (the conventions `bootstrap` assumes)."""
    if end <= start:
        raise ValueError(f"end {end} is not after start {start}")
    edges = list(np.arange(start, end, 1.0)) + [end]
    if edges[-1] - edges[-2] < 1e-9:
        edges.pop(-2)
    edges = np.asarray(edges)
    taus = np.diff(edges)
    d = discount.df(edges[1:])
    p = forward.df(edges)
    annuity = float(np.sum(taus * d))
    floating = float(np.sum(d * (p[:-1] / p[1:] - 1.0)))
    return floating / annuity, annuity


def par_quotes(frame: pd.DataFrame, currency: str, style: str, index_tenor_months: Optional[int] = None,
               min_trades: int = MIN_TRADES_PER_TENOR) -> Dict[float, float]:
    """`{tenor_years: median fixed rate}` of the spot-starting swaps of `frame` (a cleaned DDR
    table) in `currency` and `style` ("OIS" or "FxdFlt", the latter of one index tenor), at each
    standard tenor with at least `min_trades` trades."""
    swaps = frame[(frame["product"] == "swap") & (frame["currency"] == currency) & (frame["style"] == style)]
    if index_tenor_months is not None:
        swaps = swaps[swaps["index_tenor_months"] == index_tenor_months]
    if swaps.empty:
        return {}
    executed = pd.to_datetime(swaps["execution_date"])
    effective = pd.to_datetime(swaps["effective_date"])
    maturity = pd.to_datetime(swaps["maturity_date"])
    lag = (effective - executed).dt.days
    length = (maturity - effective).dt.days / 365.25
    spot = swaps[(lag >= 0) & (lag <= SPOT_START_DAYS)].assign(length=length)
    quotes = {}
    for tenor in STANDARD_TENORS:
        tolerance = TENOR_TOLERANCE[0] if tenor < 1 else TENOR_TOLERANCE[1]
        rates = spot.loc[(spot["length"] - tenor).abs() <= tolerance, "fixed_rate"]
        if len(rates) >= min_trades:
            quotes[float(tenor)] = float(rates.median())
    return quotes


def default_vol_surface(currency: str, scale: float = 1.0) -> dict:
    """The illustrative ATM normal swaption surface (wire format): the currency's level, a hump
    peaking near two-year expiries and a gentle decline in swap tenor."""
    level = VOL_LEVEL.get(currency, DEFAULT_VOL_LEVEL) * scale
    vols = []
    for option in OPTION_TENORS:
        t = _years(option)
        row = []
        for swap in SWAP_TENORS:
            u = _years(swap)
            row.append(round(level * (1.0 + 0.2 * math.exp(-((t - 2.0) ** 2) / 6.0)) * (1.0 - 0.1 * min(u, 30.0) / 30.0),
                             6))
        vols.append(row)
    return {"option_tenors": list(OPTION_TENORS), "swap_tenors": list(SWAP_TENORS), "vols": vols}


def _nearest(values: Sequence[float], x: float) -> int:
    return int(np.argmin([abs(math.log(v) - math.log(x)) for v in values]))


def implied_atm_vols(options: pd.DataFrame, discount: Curve, forward: Curve, asof: str) -> List[dict]:
    """ATM normal volatilities backed out of the European swaptions of `options` (cleaned DDR
    rows of one currency): each at-the-money option with a premium in its own currency and an
    uncapped notional, with its grid cell. Times run from the execution date, when the premium
    was paid; the forward is read off today's (`asof`) curves."""
    asof_date = pd.Timestamp(asof)
    found = []
    for _, row in options.iterrows():
        premium = row["premium"]
        if not (isinstance(premium, float) and math.isfinite(premium) and premium > 0.0):
            continue
        if row["notional_capped"] or row["premium_currency"] not in ("", row["currency"]):
            continue
        executed = pd.Timestamp(row["execution_date"])
        expiry = (pd.Timestamp(row["exercise_date"]) - executed).days / 365.25
        start = (pd.Timestamp(row["exercise_date"]) - asof_date).days / 365.25
        end = (pd.Timestamp(row["maturity_date"]) - asof_date).days / 365.25
        if expiry <= 1.0 / 52 or start <= 0.0 or end - start < 0.5:
            continue
        forward_rate, annuity = par_rate(discount, forward, start, end)
        if abs(row["fixed_rate"] - forward_rate) > ATM_BAND:
            continue
        sigma = premium / (row["notional"] * annuity) * math.sqrt(2.0 * math.pi / expiry)
        if IMPLIED_VOL_RANGE[0] <= sigma <= IMPLIED_VOL_RANGE[1]:
            found.append({"option": _nearest([_years(o) for o in OPTION_TENORS], expiry),
                          "swap": _nearest([_years(s) for s in SWAP_TENORS], end - start),
                          "vol": sigma, "id": row["dissemination_id"]})
    return found


def scaled_vol_surface(currency: str, implied: Sequence[dict]) -> Tuple[dict, Optional[float]]:
    """The default surface scaled to the median ratio of `implied` to it (the default when
    there is none), and the scale."""
    if not implied:
        return default_vol_surface(currency), None
    base = default_vol_surface(currency)["vols"]
    scale = float(np.median([q["vol"] / base[q["option"]][q["swap"]] for q in implied]))
    return default_vol_surface(currency, scale), scale


def fx_spots_from_ecb(path, currencies: Sequence[str], asof: str, base: str = "USD") -> Dict[str, float]:
    """`{"<CCY><base>": spot}` from an ECB reference-rate file, each on the latest date on or
    before `asof` (ECB quotes units of each currency per euro)."""
    frame = pd.read_csv(path, usecols=["CURRENCY", "TIME_PERIOD", "OBS_VALUE"])
    frame = frame[frame["TIME_PERIOD"] <= asof].sort_values("TIME_PERIOD")
    per_euro = frame.groupby("CURRENCY")["OBS_VALUE"].last().to_dict()
    per_euro["EUR"] = 1.0
    if base not in per_euro:
        raise ValueError(f"no ECB rate for the base currency {base} on or before {asof}")
    return {f"{c}{base}": round(per_euro[base] / per_euro[c], 10)
            for c in currencies if c != base and c in per_euro}


#: Approximate spots for a synthetic market without ECB data: units of USD per unit.
STATIC_USD_SPOTS = {"EUR": 1.10, "GBP": 1.30, "JPY": 0.0068, "AUD": 0.66, "CAD": 0.73, "CHF": 1.15,
                    "SEK": 0.095, "NOK": 0.093, "NZD": 0.60}
