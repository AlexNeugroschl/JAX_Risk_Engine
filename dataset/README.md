# Datasets

Synthetic market data and portfolios of swaps and swaptions for the engine, in USD, EUR, GBP and
JPY. Each build is a complete run request: the market, the trades and the configuration every
requested analytic needs, ready for `POST /runs`.

Nothing here is a real trade or a real day's data. The *statistics* are real: curve shapes, how
curves move, trade sizes and lengths, and product mix are measured on public data and committed in
[reference.json](reference.json). Builds work offline and are reproducible from a seed.

```bash
# 1,000 trades on the reference market, to value today
python -m dataset build --trades 1000

# Exactly 500 swaps, 300 European and 200 American swaptions
python -m dataset build --mix swap=500,european=300,american=200

# The first book for every analytic
python -m dataset build --trades 1000 --analytics npv,exposure,sensitivities,market_risk,calibration

# Another plausible market, and one request per counterparty
python -m dataset build --trades 5000 --state random --seed 7 --counterparties 10

# 1,000 plausible markets, one JSON object per line
python -m dataset markets --count 1000
```

A build writes `dataset/data/built/<name>/` (gitignored):

- `request.json`: the request body. With several counterparties, one file each
  (`request_cp001.json`, ...), because the engine values a request as one netting set.
- `market.json`: the market alone.
- `manifest.json`: the settings, and what the book holds.

To run one from Python:

```python
import json
from engine.api.requests import RunRequestSchema
from engine.run import run

body = json.load(open("dataset/data/built/1000_base_seed0/request.json"))
result = run(RunRequestSchema.model_validate(body).check())
```

## Build options

| Option | Default | Meaning |
|---|---|---|
| `--trades` | 1000 | Number of trades, in the market's proportions (about 88% swaps) |
| `--mix` | none | Exact numbers of `swap`, `european`, `bermudan`, `american` instead. Replaces `--trades`, `--products` and `--styles` |
| `--analytics` | `npv` | Any of `npv`, `exposure`, `sensitivities`, `market_risk`, `calibration` |
| `--state` | `base` | `base`: the reference day's market. `random`: another plausible one, drawn from the seed |
| `--asof` | the reference day | Any TARGET business day |
| `--seed` | 0 | Same seed, same output |
| `--counterparties` | 1 | Netting sets, of unequal size, each leaning to paying or receiving |
| `--max-age-years` | 10 | Oldest trade; 0 gives new trades only |
| `--termination-rate` | 1.0 | Trades ending early: `exp(-rate)` survive a year |
| `--currencies`, `--products` | all | Subsets of USD, EUR, GBP, JPY and of `OIS`, `Fixed-Float`, `Swaption` |
| `--styles` | `european=0.7,bermudan=0.2,american=0.1` | Shares of the swaptions |
| `--samples` | 1024 | Exposure paths |

## How it works

**Market** ([market.py](market.py)). Each curve is a Svensson curve plus three principal
components (level, slope, curvature). The components and the FX rates revert to their anchor, with
the volatility, correlations, volatility clustering (GARCH) and fat tails (Student t) of eleven
years of real daily curves. Every market is checked: forwards within bounds, and swaption variance
rising with expiry.

**History.** The same model is run backwards from today, so one consistent history supplies the
rate each old swap was struck at, its past fixings, and the scenarios for market risk.

**Book** ([trades.py](trades.py)). New trades arrive at a steady rate over past years, with real
lengths, sizes and start lags, each struck on its own day's curve. The book is what is still alive:
off-market, with the fixings its current coupons need.

**Request** ([request.py](request.py)). Only the configuration the requested analytics read (the
engine refuses the rest), checked by the engine's own validation.

## What is real and what is assumed

| Input | Source |
|---|---|
| Today's curves, EURIBOR basis | Median rates of new swaps reported to DTCC on the reference day |
| Trade length, size, start lag; swaption expiry, underlying, strike | One month of new trades reported to DTCC |
| Product and currency mix | CFTC Weekly Swaps Report, notional converted to trade counts |
| How curves move | US Treasury, ECB, Bank of England (OIS) and Japan's Ministry of Finance |
| FX spots and moves | ECB reference rates |
| Swaption volatility, USD and EUR | Average of the ATM grids in ORE's example markets, 2022 to 2025 |
| Swaption volatility, GBP and JPY | **Derived:** the USD grid scaled by how much each currency's rates have moved |
| European/Bermudan/American split, direction, long/short, settlement, mean reversion (3%) | **Assumed:** not published |

## Limits

- **No volatility smile.** The engine reads one at-the-money volatility whatever the strike, so
  there is nowhere to put a strike dimension.
- **Conventions are the engine's.** Accrual is ACT/365, and compounded overnight swaps are booked
  on a 12-month index.
- **Curve moves outside GBP are government-bond moves**; no free daily swap-curve history exists.
- **The index basis is constant in time**, so market risk has no basis risk.
- **The book's remaining lives are close to the market's, not equal.** With the default termination
  rate, 25% of overnight-swap notional has under three months left, against 34% in the CFTC report.
- **The history reverts to the reference day's curve**, so it does not replay the low rates of
  2016 to 2021. Random states cover a wider range.
- Swaps and swaptions only.

## Refreshing the statistics

```bash
python -m dataset calibrate --end 2026-12-11
```

This downloads the public data into `dataset/data/raw/` and rewrites `reference.json`; see
[calibrate.py](calibrate.py). Only aggregates are kept. The sources' terms of use are their owners':
read them before publishing anything built from the raw files.
