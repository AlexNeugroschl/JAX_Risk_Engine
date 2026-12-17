# Dataset reference

The options, methods, sources and limits of the synthetic dataset generator. **To create and use a
dataset, start with the guide: [Creating Datasets](../docs/getting-started/datasets.md).**

Nothing generated here is a real trade or a real day's data. The statistics behind it are measured on
public data and committed in [reference.json](reference.json); builds work offline and are
reproducible from a seed. A build writes `dataset/data/built/<name>/` (gitignored): `request.json`, or
one `request_cp001.json` and so on per counterparty, because the engine values a request as one netting
set; `market.json`; and `manifest.json`. `python -m dataset markets` writes random markets alone, one
JSON object per line.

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
components (level, slope, curvature), given at whole days up to 60 years, past the last payment of
any trade, so that ORE reads exactly the curve the engine does. The components and the FX rates revert to their anchor, with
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

**Checked against ORE.** A USD book, every trade type included, runs through ORE's historical VaR as it is
written, with one setting changed: ORE's optimizer can stop just short of its 1e-4 calibration
tolerance on an option far from the money and refuse the run, so the comparison sets
`bootstrap_tolerance` to 1e-3 in `config.pricing` for both
(`tests/test_dataset.py::test_ore_prices_a_generated_book_as_the_engine_does`). Books in several
currencies are beyond the ORE test tooling today.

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
- **One calibration swap index per style.** The engine's Bermudan (or American) engine takes one swap
  index for every currency (I-132). A book whose options share an index, such as a USD book, gets that
  index, as ORE would use it; one with options in EUR (6 months) and another currency (12 months)
  keeps the engine's default, 6 months.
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
