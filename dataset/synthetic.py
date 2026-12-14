"""
Synthetic portfolios of any size, with the product, currency and tenor mix of the CFTC Weekly
Swaps Report (`dataset.wsr`), reproducible from a seed.

**What the mix decides.** Each trade draws a product with probability proportional to its gross
notional outstanding, then its currency and its tenor bucket from that product's rows of the
report (currency and tenor independently: the report does not cross them). The report counts
notional, not trades; with one notional distribution for every product the two shares agree.

  * `OIS` -> a swap on the 12M index (compounded overnight, paid annually);
  * `Fixed-Float` -> a swap on the currency's usual Ibor tenor (`IBOR_TENOR_MONTHS`);
  * `Swaption` -> a European, Bermudan or American swaption (`option_styles`), the bucket read
    as its expiry (capped at ten years, the end of the volatility surface), the underlying's
    length drawn from `UNDERLYING_YEARS` (two years at least for a Bermudan or an American, so
    it has two exercise dates and a calibration helper);
  * `Basis` and `OTHER` (caps, floors, FRAs, inflation, ...) are not priced by the engine and
    are left out; the report's `Other` currencies go to `other_currencies`.

**Terms.** Swaps start at spot on the as-of date and run the bucket's tenor (whole months
below a year, whole years above); a Bermudan exercises on every fixed accrual start of a
coterminal underlying that starts at its expiry, and an American over the same window. Fixed
rates and strikes are the forward par rate on the market plus normal noise (`rate_noise_bp`),
notionals log-normal (`notional_median`, `notional_sigma`) in whole millions, payer/receiver
and long/short each one half.

**Market.** `synthetic_market` gives every currency a Nelson-Siegel zero curve, index curves at a
small basis over it and the illustrative swaption surface (`dataset.curves`); a market built from
repository data (`market.json` of a DDR build) can be used instead.
"""
import dataclasses
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import ORE

from dataset import curves as curve_tools
from dataset import wsr
from dataset.portfolio import index_curve_name, iso, market_curves, ore_date, spot, years_between

#: The report's products and what each becomes.
PRICED_PRODUCTS = ("OIS", "Fixed-Float", "Swaption")
IBOR_TENOR_MONTHS = {"USD": 3, "EUR": 6, "GBP": 6, "JPY": 6, "AUD": 6, "CAD": 3, "CHF": 6, "SEK": 3, "NOK": 6, "NZD": 3}
#: Tenor buckets as (lowest, highest) months; the open-ended last one draws from `LONG_YEARS`.
BUCKET_MONTHS = {"0-3": (1, 3), "3-6": (4, 6), "6-12": (7, 12), "12-24": (13, 24), "24-60": (25, 60), "60+": None}
LONG_YEARS = (6, 7, 8, 10, 12, 15, 20, 25, 30)
UNDERLYING_YEARS = ((1, 2), (2, 3), (3, 2), (5, 4), (7, 2), (10, 5), (15, 1), (20, 1), (30, 2))
MAX_OPTION_EXPIRY_MONTHS = 120

#: Nelson-Siegel (level, slope, curvature, decay in years) per currency.
NELSON_SIEGEL = {"USD": (0.044, -0.006, 0.006, 2.0), "EUR": (0.028, -0.006, 0.004, 2.0),
                 "GBP": (0.042, -0.004, 0.005, 2.0), "JPY": (0.016, -0.010, 0.002, 3.0),
                 "AUD": (0.042, -0.004, 0.004, 2.0), "CAD": (0.032, -0.004, 0.004, 2.0),
                 "CHF": (0.008, -0.004, 0.002, 2.0), "SEK": (0.026, -0.004, 0.003, 2.0),
                 "NOK": (0.038, -0.004, 0.003, 2.0), "NZD": (0.040, -0.006, 0.004, 2.0)}
#: Index curve spread over the discount curve, by reset tenor (the 12M index stands in for
#: compounded overnight, at no spread).
INDEX_BASIS = {1: 0.0005, 3: 0.0010, 6: 0.0015, 12: 0.0}
CURVE_TIMES = (0.0, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50)


@dataclasses.dataclass(frozen=True)
class Spec:
    trades: int
    asof: str
    seed: int = 0
    mix: Mapping = dataclasses.field(default_factory=lambda: wsr.DEFAULT_MIX)
    #: The report's currencies besides "Other", in the order given; "Other" spread evenly here.
    other_currencies: Tuple[str, ...] = ("CAD", "CHF")
    #: Shares of the swaptions by exercise style.
    option_styles: Mapping[str, float] = dataclasses.field(
        default_factory=lambda: {"european_swaption": 0.7, "bermudan_swaption": 0.2, "american_swaption": 0.1})
    rate_noise_bp: float = 25.0
    notional_median: float = 25e6
    notional_sigma: float = 1.2
    max_notional: float = 2e9


def synthetic_market(asof: str, currencies: Sequence[str], fx_spots: Optional[Mapping[str, float]] = None) -> dict:
    """A wire market on `asof`: per currency a Nelson-Siegel discount curve, index curves at
    `INDEX_BASIS` over it and the illustrative swaption surface; FX spots into USD from
    `fx_spots` or `curves.STATIC_USD_SPOTS`."""
    out = {}
    for ccy in currencies:
        level, slope, curvature, decay = NELSON_SIEGEL.get(ccy, NELSON_SIEGEL["USD"])
        rates = []
        for t in CURVE_TIMES:
            x = max(t, 1e-6) / decay
            factor = (1 - math.exp(-x)) / x
            rates.append(level + slope * factor + curvature * (factor - math.exp(-x)))
        discount = curve_tools.Curve(tuple(float(t) for t in CURVE_TIMES), tuple(rates))
        out[ccy] = {"discount_curve": discount.wire(),
                    "index_curves": {index_curve_name(ccy, m): discount.shifted(b).wire()
                                     for m, b in INDEX_BASIS.items()},
                    "swaption_vols": curve_tools.default_vol_surface(ccy)}
    spots = dict(fx_spots) if fx_spots else {f"{c}USD": s for c, s in curve_tools.STATIC_USD_SPOTS.items()}
    missing = [c for c in currencies if c != "USD" and f"{c}USD" not in spots]
    if missing:
        raise ValueError(f"no FX spot into USD for {missing}")
    return {"asof": asof, "currencies": out,
            "fx_spots": {k: v for k, v in spots.items() if k[:3] in out and k[3:] == "USD"}}


def _weights(table: Mapping[str, float], keys: Sequence[str]) -> np.ndarray:
    w = np.array([max(float(table.get(k, 0.0)), 0.0) for k in keys])
    if w.sum() <= 0:
        raise ValueError(f"no positive weight among {list(keys)}")
    return w / w.sum()


def currency_weights(mix: Mapping, product: str, other_currencies: Sequence[str]) -> Dict[str, float]:
    """A product's currency shares, the report's "Other" split evenly over `other_currencies`
    (dropped if there are none)."""
    row = mix["by_currency"][product]
    shares = {c: float(v) for c, v in row.items() if c != "Other"}
    for c in other_currencies:
        shares[c] = shares.get(c, 0.0) + float(row.get("Other", 0.0)) / len(other_currencies)
    total = sum(shares.values())
    return {c: v / total for c, v in shares.items()}


def _tenor_months(rng, bucket: str) -> int:
    bounds = BUCKET_MONTHS[bucket]
    if bounds is None:
        return 12 * int(rng.choice(LONG_YEARS))
    months = int(rng.integers(bounds[0], bounds[1] + 1))
    return months if months < 12 else 12 * max(1, round(months / 12))


def _notional(rng, spec: Spec) -> float:
    value = spec.notional_median * math.exp(spec.notional_sigma * rng.standard_normal())
    return float(min(max(1e6, round(value / 1e6) * 1e6), spec.max_notional))


def _add_months(date: ORE.Date, months: int) -> ORE.Date:
    return date + ORE.Period(months, ORE.Months)


def _strike(rng, spec: Spec, curves, asof: str, effective: ORE.Date, maturity: ORE.Date, tenor: int) -> float:
    discount, index = curves
    start, end = max(years_between(asof, effective), 0.0), years_between(asof, maturity)
    forward, _ = curve_tools.par_rate(discount, index[tenor], start, end)
    return round(forward + spec.rate_noise_bp * 1e-4 * rng.standard_normal(), 6)


def generate(spec: Spec, market: Mapping) -> List[dict]:
    """`spec.trades` wire trades on `market` (see the module docstring)."""
    from engine.instruments.bermudan_swaption import BermudanSwaptionConfig, exercisable_dates

    rng = np.random.default_rng(spec.seed)
    products = [p for p in PRICED_PRODUCTS if p in spec.mix["by_currency"]]
    product_w = _weights({p: sum(spec.mix["by_currency"][p].values()) for p in products}, products)
    by_ccy = {p: currency_weights(spec.mix, p, spec.other_currencies) for p in products}
    missing = sorted({c for p in products for c in by_ccy[p] if c not in market["currencies"]})
    if missing:
        raise ValueError(f"the market has no curves for {missing}; give them, or change other_currencies")
    buckets = list(wsr.TENOR_BUCKETS)
    by_tenor = {p: _weights(spec.mix["by_tenor"][p], buckets) for p in products}
    styles = list(spec.option_styles)
    style_w = _weights(spec.option_styles, styles)
    curves = {c: market_curves(market, c) for c in market["currencies"]}
    asof = ore_date(spec.asof)
    start = spot(asof)

    trades = []
    for n in range(spec.trades):
        product = products[rng.choice(len(products), p=product_w)]
        ccys = list(by_ccy[product])
        ccy = ccys[rng.choice(len(ccys), p=np.array(list(by_ccy[product].values())))]
        months = _tenor_months(rng, buckets[rng.choice(len(buckets), p=by_tenor[product])])
        trade = {"notional": _notional(rng, spec), "payer": bool(rng.integers(2)), "currency": ccy}
        if product != "Swaption":
            tenor = 12 if product == "OIS" else IBOR_TENOR_MONTHS.get(ccy, 3)
            maturity = _add_months(start, months)
            trade.update(trade_type="swap", trade_id=f"syn-swap-{n:07d}", effective_date=iso(start),
                         maturity_date=iso(maturity), index_tenor_months=tenor,
                         fixed_rate=_strike(rng, spec, curves[ccy], spec.asof, start, maturity, tenor))
        else:
            style = styles[rng.choice(len(styles), p=style_w)]
            tenor = IBOR_TENOR_MONTHS.get(ccy, 3)
            expiry = _add_months(asof, min(months, MAX_OPTION_EXPIRY_MONTHS))
            # A Bermudan or American needs two exercise dates at least: on a one-year underlying
            # paying annually it has one, and an American's window of one day holds no date of
            # the calibration grid (`portfolio.check_trades`).
            years = [y for y, _ in UNDERLYING_YEARS if style == "european_swaption" or y >= 2]
            length = years[rng.choice(len(years), p=_weights(dict(UNDERLYING_YEARS), years))]
            effective = spot(expiry)
            maturity = _add_months(effective, 12 * length)
            trade.update(trade_type=style, trade_id=f"syn-{style.split('_')[0]}-{n:07d}",
                         effective_date=iso(effective), maturity_date=iso(maturity), index_tenor_months=tenor,
                         fixed_rate=_strike(rng, spec, curves[ccy], spec.asof, effective, maturity, tenor),
                         long_short="Long" if rng.integers(2) else "Short")
            if style == "european_swaption":
                trade["exercise_date"] = iso(expiry)
            else:
                probe = BermudanSwaptionConfig(notional=1.0, fixed_rate=0.0, payer=True, exercise_dates=[effective],
                                               effective_date=effective, maturity_date=maturity,
                                               index_tenor_months=tenor, trade_id="probe", evaluation_date=asof)
                dates = exercisable_dates(probe)
                if style == "bermudan_swaption":
                    trade["exercise_dates"] = [iso(d) for d in dates]
                else:
                    trade.update(first_exercise_date=iso(dates[0]), last_exercise_date=iso(dates[-1]))
        trades.append(trade)
    return trades


def manifest(spec: Spec, market_source: str) -> dict:
    return {"kind": "synthetic", "asof": spec.asof, "seed": spec.seed, "requested_trades": spec.trades,
            "mix": {"report_date": spec.mix.get("report_date"), "source": spec.mix.get("source")},
            "other_currencies": list(spec.other_currencies), "option_styles": dict(spec.option_styles),
            "rate_noise_bp": spec.rate_noise_bp, "notional_median": spec.notional_median,
            "notional_sigma": spec.notional_sigma, "market": market_source}
