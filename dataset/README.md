# Datasets

Large test portfolios for the engine, written as the HTTP API's run request (`POST /runs`).
There are two kinds:

| Kind | Trades | Market | Use it for |
|---|---|---|---|
| **DDR**: real trades from swap data repositories | The swaps and European swaptions disseminated publicly under CFTC Part 43 (DTCC). There are about 15,000 a day after cleaning. | Curves built from the same day's par swaps, FX spots from the ECB, and an illustrative swaption surface. | Realistic terms: odd dates, forward starts, many currencies, already-seasoned trades. |
| **Synthetic** | Any number of swaps and European, Bermudan and American swaptions, drawn from a seed. The mix follows the CFTC Weekly Swaps Report. | Synthetic curves, or the market of a DDR build. | Scale, throughput and memory runs, and every product type. |

```bash
# Real trades: the five weekdays ending 2026-12-11, priced on 2026-12-11
python -m dataset build ddr --asof 2026-12-11 --days 5

# 100,000 synthetic trades on that day's real market
python -m dataset build synthetic --trades 100000 --asof 2026-12-11 \
    --market dataset/data/built/ddr_20261211/market.json
```

Each build writes `dataset/data/built/<name>/`:

- `request.json`: the body of `POST /runs`, or of `RunRequestSchema.model_validate(...)` in Python. By default it requests `npv` only; `--analytics npv,exposure` adds more. The `config` block (models, simulation and so on) is left at the engine's defaults, so add it for exposure or market risk.
- `market.json`: the market alone, so a synthetic build can reuse it.
- `manifest.json`: where everything came from, and every row left out or field filled in, with counts.

Before a request is written, every trade is checked the way the API checks it, and the whole
request has to pass `RunRequestSchema.check()`. A trade the engine refuses is counted in the
manifest, never written.

Building prices nothing. JAX runs on the CPU unless `JAX_PLATFORMS` says otherwise, so a build
never touches a GPU another job is using.

## Layout

```
dataset/
  download.py    fetch DTCC reports, the Weekly Swaps Report and ECB FX rates into data/raw/
  ddr.py         clean the repository reports into one row per priceable trade (data/clean/)
  curves.py      par quotes -> zero curves, swaption surfaces, FX spots
  wsr.py         the Weekly Swaps Report's product, currency and tenor mix
  synthetic.py   synthetic markets and portfolios
  portfolio.py   DDR trades, checks against the engine, writing a request
  data/          gitignored: raw/, clean/, built/
```

`dataset` imports the engine, but the engine never imports `dataset`
(`tests/test_dataset.py`).

## Sources

| Source | What it holds | Command |
|---|---|---|
| [DTCC Public Price Dissemination](https://pddata.dtcc.com/ppd/cftc): CFTC cumulative slice reports, rates | Every publicly disseminated rates trade of a day: dates, notional, fixed rate, index, option terms and premium | `python -m dataset download ddr --start ... --end ...` |
| [CFTC Weekly Swaps Report](https://www.cftc.gov/MarketReports/SwapsReports/index.htm), interest-rate table | Gross notional outstanding by product × currency and product × tenor. These are totals, with no individual trades | `python -m dataset download wsr` |
| [ECB reference rates](https://data.ecb.europa.eu/) | Daily FX spots against the euro | Fetched by `build ddr` |

A build downloads and cleans whatever it is missing. The data stays in `dataset/data/`, which is
never committed. The sources are public, but their terms of use belong to their owners: read
them before you publish a dataset.

## What the repository data does not say

The reports are anonymized, and some trade terms are not published. Each gap is filled as
follows and counted in the manifest:

| Not published | Filled with |
|---|---|
| Direction: payer or receiver, bought or sold | A seeded coin flip |
| Notional above the dissemination cap (`"250,000,000+"`) | The cap |
| Counterparties and netting sets | None: a request is one netting set |
| Exercise schedule of a cancellable swap | Not filled: the trade is left out |
| Past fixings of a seasoned swap's current coupon | Today's short rate of the index curve |
| Lifecycle events (amendments, novations, compressions) | Not applied: new trades only. A trade that a later error cancellation or termination in the same files names is left out |

The engine's trade model also differs from market conventions:
- Every accrual is ACT/365. The engine refuses ACT/360 and 30/360, which most swaps use.
- A compounded overnight leg is booked on the 12-month generic index.
- Floating spreads are 0.

Trades traded at market therefore price a little away from zero: a median of about 0.7% of
notional on 2026-12-11. That is fine for load and correctness testing. It is not a
reconciliation.

## Curves and volatilities

- **Discount curve**: the median fixed rate of each currency's spot-starting overnight index
  swaps at each standard tenor, bootstrapped as annual periods. A currency without overnight
  quotes is discounted on its most-quoted Ibor curve.
- **Index curves** (`<CCY>-SIMINDEX-<n>M`): fixed-float swaps of that reset tenor,
  bootstrapped over the discount curve. A tenor with no quotes reads the discount curve. The
  manifest says which curves are copies.
- **Swaption volatilities**: no public source publishes them, so the default is an
  illustrative ATM normal surface. `--vols scaled` scales it to the volatilities implied by the
  day's swaption premiums. Treat those with care: the reports cannot tell an ATM straddle from a
  single option, and on 2026-12-11 the implied USD level came out at about twice a plausible
  one.

## Synthetic mix

Each trade draws three things from the Weekly Swaps Report (by default the 2026-11-20 report
built into `wsr.DEFAULT_MIX`, or `--mix` with a downloaded page):
- a product, weighted by notional outstanding
- a currency, from that product's row
- a tenor bucket, from that product's row

The report's products map to the engine's like this:
- **OIS** becomes a swap on the 12-month index.
- **Fixed-Float** becomes a swap on the currency's usual Ibor tenor.
- **Swaption** splits 70/20/10 into European, Bermudan and American (`--styles`). Its tenor
  bucket is read as the option's expiry, capped at 10 years.
- **Basis** and **OTHER** are left out.
- The report's "Other" currencies are spread over `--other-currencies` (CAD and CHF by default).

Strikes are the forward par rate plus 25bp noise, and notionals are log-normal around 25
million. See the `dataset.synthetic` docstring for every parameter.
