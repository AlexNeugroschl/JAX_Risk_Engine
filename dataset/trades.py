"""
Synthetic books of swaps and swaptions on a `dataset.market.SyntheticMarket`, reproducible from a
seed, as trades in the run request's format.

**A book, not a day's trades.** New trades arrive at a steady rate over the past
`max_age_years`, each with the length, size, start lag and index seen in real new trades
(`reference()["swaps"]`, `["swaptions"]`), struck on its own trade date's simulated curve. The book
is what is still alive today: long trades of every age and only the latest short ones, off
market by however far rates have moved since, with the past fixings their current coupons need.
Trades also end early (netted away, unwound), at `termination_rate` a year; without that the book
is far longer than the market's. The default is the rate at which the overnight swaps' notional by
remaining life comes closest to the CFTC's.

**How many of each.** The CFTC publishes notional outstanding, not trade counts. A product and
currency's share of the trades is its notional outstanding over the mean size of its living
trades: short swaps are some fifty times larger than long ones, so equal notionals are very
different counts. `BookSpec.mix` sets the number of each trade type instead, and leaves only the
currencies, and overnight against fixed-float swaps, to these shares.

**Terms.** Swaps are struck at par; swaption strikes are the forward swap rate plus the distance
seen in real trades (most within a few basis points). Compounded overnight swaps are booked on the
12-month index, the engine's closest. Every option is alive, its first exercise still to come:
Europeans exercise once, Bermudans on each accrual start of the fixed leg, Americans on any day of
the first `AMERICAN_WINDOW_YEARS` of the underlying. Trades belong to counterparties of unequal size, each leaning
to paying or receiving fixed.

Assumptions, for want of public data: the share of each exercise style, the direction (one half
overall, `direction_concentration` setting how far a counterparty leans), long and short options
alike, physical settlement, and trades that arrive and end early at steady rates.
"""
import collections
import dataclasses
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import ORE

from dataset import CURRENCIES, reference
from dataset.curves import par_rate
from dataset.market import SyntheticMarket, iso, ore_date
from engine.instruments.bermudan_swaption import BermudanSwaptionConfig, exercisable_dates
from engine.instruments.schedules import SPOT_LAG_DAYS, SWAP_CALENDAR, build_vanilla_swap

PRODUCTS = ("OIS", "Fixed-Float", "Swaption")
STYLES = ("european_swaption", "bermudan_swaption", "american_swaption")
#: Every trade type of a book, as the request's `trade_type` names it.
TRADE_TYPES = ("swap", *STYLES)
#: Living trades a product's mean size is estimated on.
SIZE_SAMPLE = 20000
#: An option's first exercise, and a swap's last day, are at least this many days ahead.
MIN_LIFE_DAYS = 7
#: The least underlying, in years, with two exercise dates on its annual fixed leg.
MIN_BERMUDAN_YEARS = 2
#: An American is exercisable for at most this long (an assumption); the engine calibrates to a
#: swaption per quarter of the window.
AMERICAN_WINDOW_YEARS = 5
DAYS = 365.25


@dataclasses.dataclass(frozen=True)
class BookSpec:
    """What a book holds: `trades` of them in the market's proportions, or exactly `mix`."""
    trades: int = 0
    seed: int = 0
    currencies: Tuple[str, ...] = CURRENCIES
    products: Tuple[str, ...] = PRODUCTS
    #: Trades are up to this old; 0 gives a book of today's new trades.
    max_age_years: float = 10.0
    #: The yearly rate at which trades end before their maturity: exp(-rate) of them survive a year.
    termination_rate: float = 1.0
    #: Shares of the swaptions by exercise style.
    styles: Mapping[str, float] = dataclasses.field(
        default_factory=lambda: dict(zip(STYLES, (0.7, 0.2, 0.1))))
    #: Exact numbers by trade type (`TRADE_TYPES`), e.g. `{"swap": 500, "american_swaption": 200}`.
    #: Takes the place of `trades` (their sum), `products` and `styles`.
    mix: Optional[Mapping[str, int]] = None
    counterparties: int = 1
    #: Each counterparty's share of payer trades is Beta(c, c): larger is closer to one half.
    direction_concentration: float = 4.0

    def __post_init__(self):
        if self.mix is not None:
            if not self.mix or set(self.mix) - set(TRADE_TYPES):
                raise ValueError(f"mix must name some of {list(TRADE_TYPES)}; got {list(self.mix)}")
            if min(self.mix.values()) < 0 or any(int(n) != n for n in self.mix.values()):
                raise ValueError(f"mix must give whole numbers of trades; got {dict(self.mix)}")
            total = sum(self.mix.values())
            if self.trades not in (0, total):
                raise ValueError(f"trades is {self.trades} but mix holds {total}; give one of them")
            object.__setattr__(self, "trades", total)
        for name, allowed in (("currencies", CURRENCIES), ("products", PRODUCTS), ("styles", STYLES)):
            values = list(getattr(self, name))
            if not values or set(values) - set(allowed):
                raise ValueError(f"{name} must be some of {list(allowed)}; got {values}")
        if self.trades < 1 or self.counterparties < 1:
            raise ValueError("trades and counterparties must be at least 1")
        if self.max_age_years < 0.0 or self.termination_rate < 0.0 or self.direction_concentration <= 0.0:
            raise ValueError("max_age_years and termination_rate must not be negative, and direction_concentration "
                             "must be positive")
        if min(self.styles.values()) < 0.0 or sum(self.styles.values()) <= 0.0:
            raise ValueError(f"styles must be non-negative shares; got {dict(self.styles)}")


def history_days(max_age_years: float) -> int:
    """The business days of history a book this old needs: its trade dates, and the fixing of a
    swap starting on its trade date, two business days before."""
    return int(max_age_years * 262) + 15


# --- the statistics, sampled -------------------------------------------------------------------

def _choice(rng, shares: Mapping[str, float], size: int) -> np.ndarray:
    keys, p = np.array([int(k) for k in shares]), np.array(list(shares.values()), dtype=float)
    return rng.choice(keys, size=size, p=p / p.sum())


def _from_quantiles(rng, probabilities, quantiles, size: int, log: bool = False) -> np.ndarray:
    """Draws from the distribution with these quantiles, linear between them (in the logarithm if
    `log`) and cut off at the first and the last."""
    values = np.log(quantiles) if log else np.asarray(quantiles, dtype=float)
    draws = np.interp(rng.uniform(size=size), probabilities, values)
    return np.exp(draws) if log else draws


def _new_swaps(rng, kind: str, currency: str, size: int) -> dict:
    """New swaps as arrays: `months`, `lag_days` from trade to start, `usd` notional, `index`."""
    profile = reference()["swaps"]
    cell = profile["cells"][f"{kind}:{currency}"]
    buckets = _choice(rng, {b: x["share"] for b, x in cell["buckets"].items()}, size)
    months, lag, usd = np.zeros(size, dtype=int), np.zeros(size, dtype=int), np.zeros(size)
    for b, x in cell["buckets"].items():
        at = np.flatnonzero(buckets == int(b))
        months[at] = _choice(rng, x["months"], len(at))
        usd[at] = _from_quantiles(rng, profile["quantiles"], x["usd_notional"], len(at), log=True)
        if x["forward_days"]:
            forward = at[rng.uniform(size=len(at)) < x["forward_share"]]
            lag[forward] = _from_quantiles(rng, profile["quantiles"], x["forward_days"], len(forward), log=True)
    return {"months": months, "lag_days": lag, "usd": usd, "index": _choice(rng, cell["index_months"], size),
            "style": np.zeros(size, dtype=int), "moneyness": np.zeros(size),
            "life_days": lag + months * DAYS / 12.0}


def _new_swaptions(rng, currency: str, size: int, styles: Mapping[str, float]) -> dict:
    """New swaptions as arrays: `lag_days` from trade to (first) exercise, `months` of the
    underlying, `usd` notional, `style` (an index into `STYLES`), `moneyness`."""
    profile = reference()["swaptions"]
    joint = np.asarray(profile["joint_share"])
    shares = np.array([styles.get(s, 0.0) for s in STYLES], dtype=float)
    cells = rng.choice(joint.size, size=size, p=joint.ravel() / joint.sum())
    expiry, underlying = np.unravel_index(cells, joint.shape)
    edges = np.log(profile["expiry_buckets_years"])
    years = np.exp(edges[expiry] + rng.uniform(size=size) * np.diff(edges)[expiry])
    # Expiries are whole months, or whole years from two years on.
    in_months = np.maximum(1, np.where(years < 1.9, np.round(years * 12), 12 * np.round(years)))
    months, usd = np.zeros(size, dtype=int), np.zeros(size)
    for b, lengths in enumerate(profile["underlying_years"]):
        at = np.flatnonzero(underlying == b)
        months[at] = 12 * _choice(rng, lengths, len(at))
        usd[at] = _from_quantiles(rng, profile["quantiles"], profile["usd_notional"][b], len(at), log=True)
    style = rng.choice(len(STYLES), size=size, p=shares / shares.sum())
    months = np.where(style > 0, np.maximum(months, 12 * MIN_BERMUDAN_YEARS), months)
    lag = np.round(in_months * DAYS / 12.0).astype(int)
    return {"months": months, "lag_days": lag, "usd": usd, "style": style, "life_days": lag.astype(float),
            "index": np.full(size, profile["index_months"][currency]),
            "moneyness": _from_quantiles(rng, profile["quantiles"], profile["moneyness"], size)}


def _living(rng, spec: BookSpec, product: str, currency: str, count: int) -> dict:
    """`count` trades alive today, as arrays with their `age_days`: new trades at every age up to
    the oldest, fewer the older as some ended early, those already matured left out."""
    rate, oldest = spec.termination_rate, spec.max_age_years
    kept, found = [], 0
    while found < count:
        size = 4 * SIZE_SAMPLE
        new = (_new_swaptions(rng, currency, size, spec.styles) if product == "Swaption"
               else _new_swaps(rng, product, currency, size))
        uniform = rng.uniform(size=size)
        age = -np.log1p(uniform * np.expm1(-rate * oldest)) / rate if rate > 0.0 else uniform * oldest
        new["age_days"] = np.floor(age * DAYS).astype(int)
        alive = new["life_days"] - new["age_days"] > MIN_LIFE_DAYS + 5
        kept.append({k: v[alive] for k, v in new.items()})
        found += int(alive.sum())
    return {k: np.concatenate([part[k] for part in kept])[:count] for k in kept[0]}


def cell_shares(spec: BookSpec) -> Dict[Tuple[str, str], float]:
    """Each product and currency's share of the trades: notional outstanding over the mean size of
    its living trades (estimated from a fixed seed, so the shares do not depend on the book's)."""
    outstanding = reference()["outstanding"]["by_currency"]
    counts = {}
    for i, product in enumerate(PRODUCTS):
        for j, currency in enumerate(CURRENCIES):
            if product in spec.products and currency in spec.currencies:
                sample = _living(np.random.default_rng([i, j]), spec, product, currency, SIZE_SAMPLE)
                counts[product, currency] = outstanding[product][currency] / sample["usd"].mean()
    total = sum(counts.values())
    return {cell: n / total for cell, n in counts.items()}


def _cells(rng, spec: BookSpec) -> List[Tuple[BookSpec, str, str, int]]:
    """The trades to make, as `(spec, product, currency, count)`: the whole book in its market
    shares, or each trade type of the mix in its own."""
    if spec.mix is None:
        parts = [spec]
    else:
        parts = [dataclasses.replace(spec, mix=None, trades=int(count),
                                     **({"products": ("OIS", "Fixed-Float")} if kind == "swap"
                                        else {"products": ("Swaption",), "styles": {kind: 1.0}}))
                 for kind, count in spec.mix.items() if count]
    cells = []
    for part in parts:
        shares = cell_shares(part)
        counts = rng.multinomial(part.trades, list(shares.values()))
        cells += [(part, *cell, int(count)) for cell, count in zip(shares, counts)]
    return cells


# --- the trades --------------------------------------------------------------------------------

def _round_notional(value: float) -> float:
    """Two significant digits, as trades are quoted."""
    return float(f"{value:.1e}")


def _past_fixings(market: SyntheticMarket, currency: str, index: int, start: ORE.Date, end: ORE.Date,
                  asof: ORE.Date) -> Dict[str, float]:
    """The index on each past fixing date whose coupon is still to be paid."""
    fixings = {}
    for cashflow in build_vanilla_swap(1.0, 0.0, True, start, end, index, 0.0).floatingLeg():
        coupon = ORE.as_floating_rate_coupon(cashflow)
        if coupon.fixingDate() >= asof:
            break
        if coupon.date() > asof:
            fixings[iso(coupon.fixingDate())] = round(
                market.fixing(currency, index, coupon.fixingDate().serialNumber()), 8)
    return fixings


def generate(spec: BookSpec, market: SyntheticMarket) -> List[List[dict]]:
    """One list of trades per counterparty, together `spec.trades` trades."""
    if len(market.dates) < history_days(spec.max_age_years):
        raise ValueError(f"a book of up to {spec.max_age_years:g} years needs {history_days(spec.max_age_years)} days "
                         f"of history; the market has {len(market.dates)}")
    rng = np.random.default_rng([spec.seed, 2])
    asof = ore_date(market.asof)
    cells = _cells(rng, spec)
    spots = market.fx_spots()

    # Counterparties of unequal size, the k-th largest about 1/k of the largest, none empty.
    weights = 1.0 / np.arange(1, spec.counterparties + 1)
    owners = rng.choice(spec.counterparties, size=spec.trades, p=weights / weights.sum())
    owners[:spec.counterparties] = np.arange(spec.counterparties)[:spec.trades]
    rng.shuffle(owners)
    payer_share = rng.beta(spec.direction_concentration, spec.direction_concentration, size=spec.counterparties)

    books, n = [[] for _ in range(spec.counterparties)], 0
    for part, product, currency, count in cells:
        if count == 0:
            continue
        # A few to spare: rolling dates to business days ends some trades a day or two early.
        living = _living(rng, part, product, currency, count + 50)
        made = 0
        for k in range(count + 50):
            if made == count:
                break
            draw = {key: values[k].item() for key, values in living.items()}
            terms = _terms(product, currency, draw, market, asof)
            if terms is None:
                continue
            owner = int(owners[n])
            spot_rate = 1.0 if currency == "USD" else spots[f"{currency}USD"]
            kind = terms["trade_type"].split("_")[0]
            trade = {"trade_id": f"cp{owner + 1:03d}-{kind}-{n:07d}", **terms,
                     "notional": _round_notional(draw["usd"] / spot_rate), "currency": currency,
                     "payer": bool(rng.uniform() < payer_share[owner]), "index_tenor_months": draw["index"]}
            if product == "Swaption":
                trade["long_short"] = "Long" if rng.uniform() < 0.5 else "Short"
            books[owner].append(trade)
            made, n = made + 1, n + 1
        if made < count:
            raise RuntimeError(f"only {made} of {count} {product} {currency} trades could be dated")
    return books


def _terms(product: str, currency: str, draw: dict, market: SyntheticMarket, asof: ORE.Date):
    """The dates and the rate of one trade, or None if rolling its dates ended it."""
    day = market.day_index(asof.serialNumber() - draw["age_days"])
    traded = ORE.Date(int(market.dates[day]))
    discount, index = market.curve(currency, None, day), market.curve(currency, draw["index"], day)

    def struck(start, end, distance=0.0):
        return round(par_rate(discount, index, (start - traded) / 365.0, (end - traded) / 365.0) + distance, 6)

    if product != "Swaption":
        start = (SWAP_CALENDAR.adjust(traded + draw["lag_days"]) if draw["lag_days"] > 7
                 else SWAP_CALENDAR.advance(traded, SPOT_LAG_DAYS, ORE.Days))
        end = start + ORE.Period(draw["months"], ORE.Months)
        if end - asof < MIN_LIFE_DAYS:
            return None
        terms = {"trade_type": "swap", "effective_date": iso(start), "maturity_date": iso(end),
                 "fixed_rate": struck(start, end)}
        if start - asof < 10:
            fixings = _past_fixings(market, currency, draw["index"], start, end, asof)
            if fixings:
                terms["fixings"] = fixings
        return terms

    exercise = SWAP_CALENDAR.adjust(traded + draw["lag_days"])
    if exercise - asof < MIN_LIFE_DAYS:
        return None
    start = SWAP_CALENDAR.advance(exercise, SPOT_LAG_DAYS, ORE.Days)
    end = start + ORE.Period(draw["months"], ORE.Months)
    style = STYLES[draw["style"]]
    terms = {"trade_type": style, "effective_date": iso(start), "maturity_date": iso(end),
             "fixed_rate": struck(start, end, draw["moneyness"])}
    if style == "european_swaption":
        return {**terms, "exercise_date": iso(exercise)}
    probe = BermudanSwaptionConfig(notional=1.0, fixed_rate=0.0, payer=True, exercise_dates=[start],
                                   effective_date=start, maturity_date=end, index_tenor_months=draw["index"],
                                   trade_id="probe", evaluation_date=asof)
    dates = [iso(d) for d in exercisable_dates(probe)]
    if style == "bermudan_swaption":
        return {**terms, "exercise_dates": dates}
    return {**terms, "first_exercise_date": dates[0],
            "last_exercise_date": dates[min(AMERICAN_WINDOW_YEARS, len(dates) - 1)]}


def describe(trades: Sequence[dict], market: SyntheticMarket) -> dict:
    """Counts and notional shares of a book, for its manifest."""
    asof, spots = ore_date(market.asof), market.fx_spots()
    edges, labels = np.array([3, 6, 12, 24, 60]), ("0-3", "3-6", "6-12", "12-24", "24-60", "60+")
    months = np.array([(ore_date(t["maturity_date"]) - asof) / DAYS * 12.0 for t in trades])
    usd = np.array([t["notional"] * spots.get(f"{t['currency']}USD", 1.0) for t in trades])
    bucket = np.searchsorted(edges, months)

    def counts(key):
        return dict(collections.Counter(t[key] for t in trades).most_common())

    return {"trades": len(trades), "by_product": counts("trade_type"), "by_currency": counts("currency"),
            "payer_share": round(float(np.mean([t["payer"] for t in trades])), 3),
            "with_past_fixings": sum("fixings" in t for t in trades), "usd_notional": float(usd.sum()),
            "median_usd_notional": float(np.median(usd)),
            "remaining_months": {label: {"trades": int((bucket == i).sum()),
                                         "notional_share": round(float(usd[bucket == i].sum() / usd.sum()), 4)}
                                 for i, label in enumerate(labels)}}
