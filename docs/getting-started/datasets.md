# Creating Datasets

This guide shows how to create a test portfolio with realistic market data, run it through the
engine, and understand where the numbers come from. No finance background is needed.

A **dataset** is one file with everything the engine needs for a run:

- **Trades**: interest rate swaps and swaptions (options on swaps), in USD, EUR, GBP and JPY.
- **Market data**: interest rate curves, FX rates and swaption volatilities.
- **Settings**: what the engine needs to know for the calculations you ask for.

The trades and markets are made up, but they follow patterns measured in real ones. Creating a
dataset needs no internet connection, and it runs on the CPU.

## Contents

- [Quick start](#quick-start)
- [Choosing the trades](#choosing-the-trades)
- [Choosing the market](#choosing-the-market)
- [Choosing the calculations](#choosing-the-calculations)
- [What is in the output](#what-is-in-the-output)
- [How the data is generated](#how-the-data-is-generated)
- [What is real and what is not](#what-is-real-and-what-is-not)
- [Common questions](#common-questions)

## Quick start

Run these from the repository root. `python` means the project's own interpreter:
`.venv\Scripts\python.exe` on Windows, `.venv/bin/python` on Linux. If you have not installed the
project yet, see [Setting up](user-guide.md#setting-up).

**1. Create a dataset** of 1,000 trades:

```bash
python -m dataset build --trades 1000 --name my_book
```

This takes a few seconds and writes the folder `dataset/data/built/my_book/`.

**2. Run it through the engine.** Save this as `run_dataset.py` in the repository root:

```python
import json

from engine.api.requests import RunRequestSchema
from engine.run import run

body = json.load(open("dataset/data/built/my_book/request.json"))
result = run(RunRequestSchema.model_validate(body).check())

print("Portfolio value in USD:", round(result.portfolio.base_npv))
for trade, value in list(zip(body["portfolio"], result.portfolio.base_npv_per_trade))[:5]:
    print(trade["trade_id"], trade["trade_type"], trade["currency"], round(value))
```

Then run it:

```bash
python run_dataset.py
```

The first run is the slowest, because the engine compiles its calculations: allow a few minutes on
a CPU (it took about one on a desktop computer).

**Using the HTTP server instead?** Send `request.json` as the body of `POST /runs`; see the
[API Guide](api-guide.md#how-a-run-works).

## Choosing the trades

**A realistic mix.** Give only a total, and the trade types follow the real market. For 1,000 trades
that is about 880 swaps, 85 European, 25 Bermudan and 10 American swaptions.

```bash
python -m dataset build --trades 1000
```

**Exact numbers.** Use `--mix` with any of `swap`, `european`, `bermudan` and `american`:

```bash
python -m dataset build --mix swap=500,european=300,american=200
```

| Trade type | What it is |
|---|---|
| `swap` | Exchange a fixed interest rate for a floating one |
| `european` | The right to enter a swap on one date |
| `bermudan` | The right to enter a swap on any of several dates, one a year |
| `american` | The right to enter a swap on any day in a window of up to five years |

You can add these to either command:

| To get | Add |
|---|---|
| Only some currencies | `--currencies USD,EUR` |
| Different trades | `--seed 5` (any whole number) |
| Only brand-new trades | `--max-age-years 0` |
| Trades split between 10 trading partners | `--counterparties 10` |

## Choosing the market

| To get | Add |
|---|---|
| The standard market, the same every time (the default) | nothing |
| A different but plausible market | `--state random --seed 5` |

The standard market is based on real rates from 11 December 2026. A random one may have higher or
lower rates, a curve that slopes the other way, or calmer or wilder volatility. The seed picks which
one you get: the same seed always gives the same market and the same trades.

To create many markets without any trades, for example to test a model under 1,000 conditions:

```bash
python -m dataset markets --count 1000
```

This writes one file with one market per line.

## Choosing the calculations

By default a dataset asks for today's value of each trade. Use `--analytics` to ask for more, and the
settings each one needs are filled in for you:

```bash
python -m dataset build --trades 50 --analytics npv,exposure --samples 128 --name my_exposure
```

| Name | What you get |
|---|---|
| `npv` | Today's value of every trade |
| `exposure` | How much a trading partner could owe you in the future |
| `sensitivities` | How each value changes when rates or volatilities move |
| `market_risk` | How much the portfolio could lose over ten days (VaR and Expected Shortfall) |
| `calibration` | The interest rate models fitted to the market's volatilities |

Everything except `npv` and `calibration` values each trade many times, so it takes much longer.
**Start with about 50 trades** and increase from there. For `exposure`, `--samples` sets the number of
simulated futures (1,024 by default); fewer is faster and less precise.

The results are in `result.portfolio` (value, exposure and sensitivities), `result.market_risk` and
`result.calibration`. The [API Guide](api-guide.md#analytics) explains each figure.

## What is in the output

Each build writes a folder in `dataset/data/built/`. Without `--name` it is named after the size, market
and seed only, such as `1000_base_seed0`. Building again with the same name replaces the folder, so
give a `--name` to anything you want to keep. Git ignores these folders.

| File | Contents |
|---|---|
| `request.json` | The whole dataset: this is the file you give the engine |
| `manifest.json` | A summary: your settings, and the number of trades of each type and currency |
| `market.json` | The market data on its own, to look at |

With `--counterparties 10` there are ten request files, `request_cp001.json` to
`request_cp010.json`. The engine treats each file as one trading partner's trades, so run them one
at a time.

A trade is a short record. This one is a swap of USD 48 million that receives 4.3747% a year for
ten years:

```json
{
  "trade_id": "cp001-swap-0000001",
  "trade_type": "swap",
  "currency": "USD",
  "notional": 48000000.0,
  "fixed_rate": 0.043747,
  "payer": false,
  "effective_date": "2026-10-19",
  "maturity_date": "2036-10-19",
  "index_tenor_months": 12,
  "fixings": {"2026-10-15": 0.0399215}
}
```

`payer: false` means it receives the fixed rate. `fixings` holds the floating rate that was already
set for the current period, because this swap started before today.

## How the data is generated

```
real public data ──▶ reference.json ──▶ 1. market ──▶ 2. trades ──▶ 3. request.json
   (done once)        (saved patterns)      (every build)
```

**Before any build: the patterns.** Public data on real trades and interest rates was measured once,
and the results saved in [`dataset/reference.json`](../../dataset/reference.json). It holds
statistics, such as typical trade sizes and how much rates move in a day, and no real trades.

**Step 1: the market.** The generator starts from the standard market, or from a random variation of
it. It then invents a daily history leading up to today, in which rates, currencies and volatility
move as they did in real markets: mostly small changes, some rough periods, and countries moving
partly together.

**Step 2: the trades.** For each trade, the generator:

1. picks a type and currency;
2. picks a length, a size and a trade date from the real patterns (short swaps, for example, are much
   larger than long ones);
3. sets the fixed rate to the market rate on its trade date, taken from the invented history;
4. looks up any floating rates already set since then.

This is why older trades have gained or lost value, as in a real portfolio, while swaps made today
are worth almost nothing.

**Step 3: the request.** The market, the trades and the settings are combined, then checked with the
engine's own validation before the file is written.

## What is real and what is not

| Part | Based on |
|---|---|
| Interest rate curves | Rates of real swaps reported to DTCC, a US trade repository |
| How rates and currencies move | Eleven years of data from the US Treasury, ECB, Bank of England and Japan's Ministry of Finance |
| Trade sizes, lengths and start dates | One month of real trades reported to DTCC |
| Share of each currency, and of swaps against swaptions | Market totals published by the CFTC, a US regulator |
| Volatilities, USD and EUR | Sample markets that come with ORE, the open-source engine this project is checked against |
| Volatilities, GBP and JPY | Estimated from the USD ones |
| Split between European, Bermudan and American | Our assumption: 70%, 20% and 10% |
| Which side of each trade you are on | Random |

**Good for:** testing speed and memory, finding errors, comparing precision settings, and trying the
engine on a portfolio that behaves like a real one.

**Not for:** decisions about real money, or checking prices against a bank's. Keep in mind:

- The engine uses one volatility per option, whatever its strike rate. Real markets vary it, so
  options far from the current rate are less realistic.
- Some market conventions are simplified, such as how days are counted.
- Bonds are not generated yet.

## Common questions

**Can I use `--mix` and `--trades` together?** No. `--mix` already says how many trades there are, so
using both gives an error. The same goes for `--products` and `--styles`.

**Why did I get the same dataset twice?** The seed is 0 unless you change it. Add `--seed 1`.

**Can I choose the date?** Yes, with `--asof 2026-12-15`. It must be a European business day. The
market's starting point stays the one measured on 11 December 2026.

**How big can it be?** Building 100,000 trades takes about a minute on a desktop computer and gives a
27 MB file. The largest portfolio priced so far is 3,000 trades, so increase the size in steps.

**Where is the full list of options?** Run `python -m dataset build --help`, or see the
[dataset reference](../../dataset/README.md), which also covers the methods and their limits.
