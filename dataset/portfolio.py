"""
Run requests from datasets: trades in the wire format, checked by the engine, written to disk.

`build_ddr` converts a cleaned DDR table (`dataset.ddr`) into a market and a portfolio valued on
one date; `dataset.synthetic` makes its portfolios with the helpers here. Both end in
`write_request`, which checks every trade as the HTTP API would (`engine.api.requests`): a trade
the engine refuses is dropped and counted by its reason, and the whole request then passes
`RunRequestSchema.check()` before anything is written.

What a DDR trade does not publish is filled in, and every fill is counted in the manifest:

  * **direction** (payer or receiver, long or short): drawn at random from the seed;
  * **capped notionals**: kept at the published cap;
  * **day count**: ACT/365 (the engine refuses ACT/360 and 30/360, which most swaps accrue on);
  * **floating spread**: 0;
  * **historical fixings**: a swap that started before the as-of date needs the fixing of its
    current coupon, which the reports do not carry; it is filled with today's short rate of the
    trade's index curve;
  * **a swaption's underlying start**: two TARGET business days after its exercise.
"""
import collections
import datetime as dt
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import ORE
import pandas as pd

from dataset import BUILT_DIR
from dataset import curves as curve_tools

OPTION_TYPES = ("european_swaption", "bermudan_swaption", "american_swaption")


# --- dates -------------------------------------------------------------------------------------

def ore_date(value) -> ORE.Date:
    if isinstance(value, ORE.Date):
        return value
    if isinstance(value, dt.date):
        value = value.isoformat()
    return ORE.DateParser.parseISO(str(value))


def iso(date: ORE.Date) -> str:
    return f"{date.year():04d}-{int(date.month()):02d}-{date.dayOfMonth():02d}"


def spot(date) -> ORE.Date:
    """Two TARGET business days after `date` (the engine's swap calendar and spot lag)."""
    from engine.instruments.schedules import SPOT_LAG_DAYS, SWAP_CALENDAR
    return SWAP_CALENDAR.advance(ore_date(date), SPOT_LAG_DAYS, ORE.Days)


def years_between(start, end) -> float:
    """ACT/365 years from `start` to `end`: the engine's time axis."""
    return (ore_date(end).serialNumber() - ore_date(start).serialNumber()) / 365.0


# --- market ------------------------------------------------------------------------------------

def index_curve_name(currency: str, tenor_months: int) -> str:
    return f"{currency}-SIMINDEX-{tenor_months}M"


def market_curves(market: Mapping, currency: str) -> Tuple[curve_tools.Curve, Dict[int, curve_tools.Curve]]:
    """A wire market's discount curve of `currency` and its index curves by tenor in months."""
    data = market["currencies"][currency]
    prefix = f"{currency}-SIMINDEX-"
    index = {int(name[len(prefix):-1]): curve_tools.Curve.from_wire(c)
             for name, c in data["index_curves"].items() if name.startswith(prefix)}
    return curve_tools.Curve.from_wire(data["discount_curve"]), index


def market_from_ddr(frame: pd.DataFrame, asof: str, currencies: Optional[Sequence[str]], fx_path: Optional[Path],
                    vols: str = "default", log=print) -> Tuple[dict, dict]:
    """The wire market on `asof` from a cleaned DDR table (see `dataset.curves`): a currency
    is in it if its swaps give a discount curve (overnight swaps, else its most quoted Ibor
    tenor) and the ECB file an FX spot. `vols` is "default" (the illustrative surface) or
    "scaled" (scaled to the volatilities implied by the table's swaptions). Returns the market
    and a report of what each curve was built from."""
    candidates = currencies or sorted(frame["currency"].unique())
    built, report = {}, {}
    for ccy in candidates:
        ois = curve_tools.par_quotes(frame, ccy, "OIS")
        ibor = {m: curve_tools.par_quotes(frame, ccy, "FxdFlt", m) for m in (1, 3, 6, 12)}
        ibor = {m: q for m, q in ibor.items() if len(q) >= curve_tools.MIN_TENORS}
        entry = {}
        if len(ois) >= curve_tools.MIN_TENORS:
            discount = curve_tools.bootstrap(ois)
            entry["discount"] = {"from": "OIS", "quotes": ois}
        elif ibor:
            m = max(ibor, key=lambda k: len(ibor[k]))
            discount = curve_tools.bootstrap(ibor[m])
            entry["discount"] = {"from": f"FxdFlt {m}M (no overnight quotes)", "quotes": ibor[m]}
        else:
            report[ccy] = {"skipped": "too few quoted tenors for a curve"}
            continue
        index = {}
        for m in curve_tools.INDEX_TENORS_MONTHS:
            if m in ibor:
                index[m] = curve_tools.bootstrap(ibor[m], discount)
                entry[f"index {m}M"] = {"from": f"FxdFlt {m}M", "quotes": ibor[m]}
            else:
                index[m] = discount
                entry[f"index {m}M"] = {"from": "discount curve (no quotes)"}
        options = frame[(frame["product"] == "european_swaption") & (frame["currency"] == ccy)]
        implied = curve_tools.implied_atm_vols(options, discount, index[12], asof) if vols == "scaled" else []
        surface, scale = curve_tools.scaled_vol_surface(ccy, implied)
        entry["swaption_vols"] = {"from": "illustrative surface" + (f" scaled by {scale:.3f} to the median of "
                                                                    f"{len(implied)} implied ATM vols" if scale else ""),
                                  "implied": implied}
        built[ccy] = {"discount_curve": discount.wire(),
                      "index_curves": {index_curve_name(ccy, m): c.wire() for m, c in index.items()},
                      "swaption_vols": surface}
        report[ccy] = entry
    fx = curve_tools.fx_spots_from_ecb(fx_path, list(built), asof) if fx_path else {}
    for ccy in list(built):
        if ccy != "USD" and f"{ccy}USD" not in fx:
            report[ccy] = {"skipped": "no ECB FX rate"}
            del built[ccy]
    if not built:
        raise ValueError(f"no currency in the data gives a market on {asof}")
    log(f"market on {asof}: {', '.join(sorted(built))}")
    return {"asof": asof, "currencies": built, "fx_spots": {k: v for k, v in fx.items() if k[:3] in built}}, report


# --- trades ------------------------------------------------------------------------------------

def _past_fixings(effective: str, maturity: str, tenor_months: int, asof: ORE.Date, rate: float) -> Dict[str, float]:
    """`rate` for every floating coupon fixed before `asof` and paid after it."""
    from engine.instruments.schedules import build_vanilla_swap
    swap = build_vanilla_swap(1.0, 0.0, True, ore_date(effective), ore_date(maturity), tenor_months, 0.0)
    out = {}
    for cashflow in swap.floatingLeg():
        coupon = ORE.as_floating_rate_coupon(cashflow)
        if coupon.fixingDate() < asof < coupon.date():
            out[iso(coupon.fixingDate())] = round(rate, 10)
    return out


def ddr_trades(frame: pd.DataFrame, market: Mapping, seed: int, max_trades: Optional[int] = None
               ) -> Tuple[List[dict], collections.Counter, collections.Counter]:
    """The cleaned DDR rows of `frame` live on the market's date and in its currencies, as wire
    trades; with `max_trades`, a seeded sample of them. Returns the trades, the rows left out by
    reason, and the counts of each filled-in field."""
    asof_iso = market["asof"]
    asof = ore_date(asof_iso)
    rng = np.random.default_rng(seed)
    skipped, filled = collections.Counter(), collections.Counter()
    rows = frame
    keep = rows["currency"].isin(list(market["currencies"]))
    skipped["currency not in the market"] += int((~keep).sum())
    rows = rows[keep]
    late = rows["execution_date"] > asof_iso
    skipped["executed after the as-of date"] += int(late.sum())
    rows = rows[~late]
    ended = np.where(rows["product"] == "swap", rows["maturity_date"] <= asof_iso,
                     rows["exercise_date"].fillna("") <= asof_iso)
    skipped["matured or expired by the as-of date"] += int(ended.sum())
    rows = rows[~ended]
    if max_trades is not None and len(rows) > max_trades:
        rows = rows.sample(n=max_trades, random_state=seed)
    short_rates = {}
    fixed_by = iso(asof + ORE.Period(10, ORE.Days))
    trades = []
    for row in rows.itertuples(index=False):
        payer = bool(rng.integers(2))
        trade = {"trade_id": f"ddr-{row.dissemination_id}", "notional": float(row.notional),
                 "fixed_rate": float(row.fixed_rate), "payer": payer, "currency": row.currency,
                 "index_tenor_months": int(row.index_tenor_months)}
        filled["direction"] += 1
        filled["capped notional kept at the cap"] += int(bool(row.notional_capped))
        if row.day_count_code not in ("A005", ""):
            filled[f"day count {row.day_count_code} booked as ACT/365"] += 1
        if row.product == "swap":
            trade.update(trade_type="swap", effective_date=row.effective_date, maturity_date=row.maturity_date)
            # A swap starting at spot fixed its first coupon two business days earlier, so one
            # starting a few days after the as-of date may still have fixed before it.
            if row.effective_date < fixed_by:
                key = (row.currency, int(row.index_tenor_months))
                if key not in short_rates:
                    _, index = market_curves(market, row.currency)
                    short_rates[key] = float(index[key[1]].rates[0])
                fixings = _past_fixings(row.effective_date, row.maturity_date, key[1], asof, short_rates[key])
                if fixings:
                    trade["fixings"] = fixings
                    filled["past fixings from today's short rate"] += 1
        else:
            trade.update(trade_type="european_swaption", exercise_date=row.exercise_date,
                         effective_date=iso(spot(row.exercise_date)), maturity_date=row.maturity_date,
                         long_short="Long" if rng.integers(2) else "Short")
            if trade["effective_date"] >= row.maturity_date:
                skipped["underlying shorter than its spot lag"] += 1
                continue
            filled["underlying start at exercise plus spot"] += 1
        trades.append(trade)
    return trades, skipped, filled


# --- checking and writing ----------------------------------------------------------------------

def check_trades(market: Mapping, trades: Iterable[dict]) -> Tuple[List[dict], collections.Counter, Dict[str, str]]:
    """The trades of `trades` the engine accepts on `market`: each built as the HTTP API builds
    it, in a currency of the market whose index curve it names, an option where the market has
    swaption volatilities, and not matured or expired; a Bermudan or American with at least one
    calibration helper under the default engine settings (`LgmSwaptionEngineConfig()`: an
    American whose window holds no date of the reference calibration grid is refused when
    priced, as ORE refuses it). Returns the kept trades, the refused ones counted by reason, and
    one example message per reason."""
    from pydantic import TypeAdapter, ValidationError

    from engine.api.requests import MarketSchema, MarketTradeSchema
    from engine.pricing.bermudan import calibration_basket
    from engine.pricing.config import LgmSwaptionEngineConfig

    default_engine = LgmSwaptionEngineConfig()
    built_market = MarketSchema.model_validate(market).to_dataclass()
    adapter = TypeAdapter(MarketTradeSchema)
    kept, refused, examples = [], collections.Counter(), {}

    def refuse(reason, message):
        refused[reason] += 1
        examples.setdefault(reason, message)

    for trade in trades:
        ccy = trade.get("currency", "USD")
        if ccy not in market["currencies"]:
            refuse("currency not in the market", trade["trade_id"])
            continue
        data = market["currencies"][ccy]
        if trade["trade_type"] != "bond" and index_curve_name(ccy, trade.get("index_tenor_months", 6)) not in data[
                "index_curves"]:
            refuse("index curve not in the market", trade["trade_id"])
            continue
        if trade["trade_type"] in OPTION_TYPES and not data.get("swaption_vols"):
            refuse("no swaption volatilities", trade["trade_id"])
            continue
        try:
            config = adapter.validate_python(trade).to_dataclass(built_market.asof, trade["trade_id"])
        except (ValidationError, ValueError, TypeError, RuntimeError) as exc:
            refuse(f"refused by the engine ({type(exc).__name__})", f"{trade['trade_id']}: {exc}")
            continue
        expired = config.is_expired() if hasattr(config, "is_expired") else not (
            config.maturity_date > built_market.asof)
        if expired:
            refuse("matured or expired", trade["trade_id"])
            continue
        if trade["trade_type"] in ("bermudan_swaption", "american_swaption") and not calibration_basket(
                config, default_engine, built_market.asof):
            refuse("no calibration helper on the default reference grid", trade["trade_id"])
            continue
        kept.append(trade)
    return kept, refused, examples


def write_request(name: str, market: dict, trades: List[dict], manifest: dict,
                  analytics: Sequence[str] = ("npv",), out_dir: Optional[Path] = None, log=print) -> Path:
    """Check `trades` (`check_trades`), then the whole request (`RunRequestSchema.check`), and
    write `<out_dir or dataset/data/built>/<name>/`: `request.json` (the body of `POST /runs`),
    `market.json` (reusable by `dataset.synthetic`) and `manifest.json` (`manifest` with the
    checks' counts)."""
    from engine.api.requests import RunRequestSchema

    kept, refused, examples = check_trades(market, trades)
    request = {"market": market, "portfolio": kept, "analytics": list(analytics)}
    RunRequestSchema.model_validate(request).check()
    target = (out_dir or BUILT_DIR) / name
    target.mkdir(parents=True, exist_ok=True)
    counts = collections.Counter(t["trade_type"] for t in kept)
    manifest = dict(manifest, trades=len(kept), by_product=dict(sorted(counts.items())),
                    by_currency=dict(collections.Counter(t.get("currency", "USD") for t in kept).most_common()),
                    refused_by_engine=dict(refused), refused_examples=examples, analytics=list(analytics),
                    written=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    for file, payload, indent in (("request.json", request, None), ("market.json", market, 1),
                                  ("manifest.json", manifest, 1)):
        (target / file).write_text(json.dumps(payload, indent=indent, default=_json_default), encoding="utf-8")
    log(f"{target}: {len(kept)} trades ({', '.join(f'{k} {v}' for k, v in sorted(counts.items()))})"
        + (f"; {sum(refused.values())} refused" if refused else ""))
    return target


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    raise TypeError(f"not JSON serializable: {value!r}")
