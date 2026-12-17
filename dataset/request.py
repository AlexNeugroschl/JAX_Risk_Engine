"""
Run requests from a synthetic market and book: the configuration each analytic needs, the engine's
own checks, and the files written.

The engine refuses a request that lacks a section an analytic needs, and one that carries a
section no requested analytic reads (`engine.run.run_request`), so `run_config` writes exactly
what the analytics asked for read:

  * every analytic of a book with Bermudans or Americans: the model each is priced on, its
    `REVERSION` and the swap index its swaptions are built on (`_option_engine`);
  * `npv`, `sensitivities`: nothing else;
  * `exposure`: a calibrated rate model per currency, FX volatilities and correlations (measured:
    `reference()["dynamics"]`), and the simulation dates and paths;
  * `calibration`: the same rate models alone;
  * `market_risk`: historical scenarios, the simulated daily history of every curve the book reads.

`config` is a starting point: every other setting is the engine's default, and the reversion is an
assumption (`REVERSION`).
"""
import datetime as dt
import json
import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import ORE
from pydantic import TypeAdapter

from dataset import BUILT_DIR, reference
from dataset.market import PILLARS, SyntheticMarket, iso, ore_date
from dataset.trades import describe
from engine.api.requests import MarketSchema, MarketTradeSchema, RunRequestSchema
from engine.instruments.schedules import SWAP_CALENDAR
from engine.market_data.market import index_name
from engine.pricing.bermudan import calibration_basket
from engine.pricing.config import LgmSwaptionEngineConfig
from engine.run import ANALYTICS

BASE_CURRENCY = "USD"
#: Mean reversion of every rate model, in the simulation and in pricing Bermudans and Americans: an
#: assumption, as the engine fits no quote with it.
REVERSION = 0.03
#: The models' calibration basket: swaptions on swaps that all end in ten years.
CALIBRATION_EXPIRIES = ("1Y", "2Y", "3Y", "5Y", "7Y")
CALIBRATION_TERMS = ("9Y", "8Y", "7Y", "5Y", "3Y")
#: Simulation dates after today, as far as the first past the book's last maturity.
SIMULATION_TENORS = ("3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y", "40Y", "50Y")
RISK_HORIZON_DAYS = 10
RISK_HISTORY_DAYS = 500


def simulation_dates(asof: str, trades: Sequence[dict]) -> List[str]:
    today, last = ore_date(asof), max(ore_date(t["maturity_date"]) for t in trades)
    dates = []
    for tenor in SIMULATION_TENORS:
        dates.append(SWAP_CALENDAR.advance(today, ORE.Period(tenor)))
        if dates[-1] >= last:
            break
    return [iso(d) for d in dates]


def rate_models(currencies: Sequence[str]) -> dict:
    """An LGM per currency, calibrated to the market's swaptions on the index its options use."""
    index = reference()["swaptions"]["index_months"]
    return {c: {"model": "LGM", "reversion": REVERSION, "calibration_expiries": list(CALIBRATION_EXPIRIES),
                "calibration_terms": list(CALIBRATION_TERMS), "swap_index": {"index_tenor_months": index[c]}}
            for c in currencies}


def _option_engine(options: Sequence[dict]) -> dict:
    """The LGM engine of the book's Bermudans, or of its Americans. Their calibration swaptions are
    built on the options' own index, as a currency's are in ORE. The engine takes one swap index for
    every currency (I-132), so a book whose options are on several indices keeps its default."""
    engine, indices = {"reversion": REVERSION}, {t["index_tenor_months"] for t in options}
    if len(indices) == 1:
        engine["swap_index"] = {"index_tenor_months": indices.pop()}
    return engine


def _simulation_models(currencies: Sequence[str]) -> dict:
    """The rate models with the FX volatilities and the correlations of the measured moves: a
    currency's rate factor is its first principal component (the level)."""
    dynamics = reference()["dynamics"]
    names, correlation = dynamics["factors"], dynamics["correlation"]
    foreign = [c for c in currencies if c != BASE_CURRENCY]
    factors = {f"IR:{c}": names.index(f"{c}:1") for c in currencies}
    factors.update({f"FX:{c}USD": names.index(f"FX:{c}USD") for c in foreign})
    labels = list(factors)
    return {"ir": rate_models(currencies),
            "fx_volatilities": {c: round(dynamics["daily_volatility"][factors[f"FX:{c}USD"]] * math.sqrt(252), 4)
                                for c in foreign},
            "correlations": [{"factor1": a, "factor2": b, "value": correlation[factors[a]][factors[b]]}
                             for i, a in enumerate(labels) for b in labels[i + 1:]]}


def _historical_scenarios(market: SyntheticMarket, trades: Sequence[dict]) -> dict:
    days = RISK_HISTORY_DAYS + RISK_HORIZON_DAYS
    if len(market.dates) < days:
        raise ValueError(f"market_risk needs {days} days of history; the market has {len(market.dates)}")
    recent = slice(len(market.dates) - days, None)
    labels, columns = [], []
    for ccy in sorted({t["currency"] for t in trades}):
        tenors = sorted({t["index_tenor_months"] for t in trades if t["currency"] == ccy})
        for name, months in [(f"discount:{ccy}", None)] + [(f"index:{index_name(ccy, m)}", m) for m in tenors]:
            labels += [f"{name}/{t:g}y" for t in PILLARS]
            columns.append(market.rates(ccy, months, recent))
    return {"source": "historical", "factors": labels, "horizon_days": RISK_HORIZON_DAYS,
            "history": np.round(np.concatenate(columns, axis=1), 8).tolist(),
            "dates": [iso(ORE.Date(int(s))) for s in market.dates[recent]]}


def run_config(analytics: Sequence[str], market: SyntheticMarket, trades: Sequence[dict], samples: int = 1024) -> dict:
    """The request's `config` section for `analytics` (see the module docstring)."""
    unknown = [a for a in analytics if a not in ANALYTICS]
    if unknown or not analytics:
        raise ValueError(f"analytics must be some of {list(ANALYTICS)}; got {list(analytics)}")
    currencies = sorted({BASE_CURRENCY} | {t["currency"] for t in trades})
    config = {}
    options = {style: [t for t in trades if t["trade_type"] == f"{style}_swaption"] for style in ("american", "bermudan")}
    if any(options.values()) and set(analytics) != {"calibration"}:
        config["pricing"] = {style: _option_engine(held) for style, held in options.items() if held}
    if "exposure" in analytics:
        config["models"] = _simulation_models(currencies)
        config["simulation"] = {"dates": simulation_dates(market.asof, trades), "samples": samples,
                                "seed": market.seed}
    elif "calibration" in analytics:
        config["models"] = {"ir": rate_models(currencies)}
    if "market_risk" in analytics:
        config["market_risk"] = {"scenarios": _historical_scenarios(market, trades)}
    return config


def build_request(market: SyntheticMarket, trades: Sequence[dict], analytics: Sequence[str] = ("npv",),
                  samples: int = 1024) -> dict:
    """The run request for one netting set, checked: each trade as the engine builds it, the
    whole as the HTTP API admits it (`RunRequestSchema.check`), and one thing both leave to the
    pricing, that a Bermudan or American has swaptions to calibrate to."""
    currencies = sorted({BASE_CURRENCY} | {t["currency"] for t in trades})
    body = {"market": market.wire(currencies), "analytics": list(analytics),
            "config": run_config(analytics, market, trades, samples)}
    if set(analytics) != {"calibration"}:
        body["portfolio"] = list(trades)
    RunRequestSchema.model_validate(body).check()
    engine, adapter = LgmSwaptionEngineConfig(reversion=REVERSION), TypeAdapter(MarketTradeSchema)
    asof = MarketSchema.model_validate(body["market"]).to_dataclass().asof
    for trade in trades:
        if trade["trade_type"] in ("bermudan_swaption", "american_swaption"):
            option = adapter.validate_python(trade).to_dataclass(asof, trade["trade_id"])
            if not calibration_basket(option, engine, asof):
                raise ValueError(f"{trade['trade_id']} has no swaption to calibrate to")
    return body


def write(name: str, market: SyntheticMarket, books: Sequence[Sequence[dict]], analytics: Sequence[str],
          samples: int, settings: dict, out_dir: Optional[Path] = None) -> Tuple[Path, dict]:
    """Write `<out_dir or dataset/data/built>/<name>/`: one request per counterparty (the engine
    values a request as one netting set), `request.json` if there is only one, else
    `request_cp001.json` and so on; `market.json`; and `manifest.json`, the settings and what the
    book holds. Returns the directory and the manifest."""
    target = (out_dir or BUILT_DIR) / name
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob("request*.json"):
        old.unlink()                            # of an earlier build with more counterparties
    files = {}
    for i, trades in enumerate(books):
        if trades:
            file = "request.json" if len(books) == 1 else f"request_cp{i + 1:03d}.json"
            body = build_request(market, trades, analytics, samples)
            (target / file).write_text(json.dumps(body), encoding="utf-8")
            files[file] = len(trades)
    manifest = {"settings": settings, "requests": files,
                "book": describe([t for trades in books for t in trades], market),
                "reference": {k: reference()[k] for k in ("asof", "trades_from")},
                "written": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    (target / "market.json").write_text(json.dumps(market.wire(), indent=1), encoding="utf-8")
    (target / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return target, manifest
