# Architecture

## Plain-language summary

The codebase is organized as three independent modules — the simulation module, the
instrument pricers, and the risk aggregation module — plus a shared foundation layer
(model math and ORE trade-building, factored out of the instrument pricers so no formula
or schedule-building loop is implemented twice), a calibration engine, a shared library of
example configurations, and a test suite that checks every module's output against ORE.
Each module reads the output of the one before it, but none of them know about each
other's internal details — they agree only on the *shape* of the data passed between
them. That decoupling is deliberate: it means another module (say, a new instrument
pricer) could be added later without touching the others at all.

## One pricing pipeline

`price_portfolio` takes today's `Market`, the trades, and the run configuration, `RunConfig`
(`engine/run/config.py`): the simulation and its model per currency, the engine per
product, the Greeks method and settings, the precision per stage, the reporting currency,
with ORE's defaults ([The Portfolio Entry Point](../reference/portfolio-entrypoint.md#runconfig)).
It reproduces ORE's classic pipeline: trades name their currency and index, the market
supplies curves and volatilities, the configuration supplies the models and engines.

```
   Market + CamConfig ──calibrate (engine.calibration.cam)──► CrossAssetModel
        (per currency: LgmConfig, or HullWhiteConfig, ORE's <LGM> in either parametrization)
        ──simulate (engine.market_simulation.config)──► ScenarioMarket
             [paths, dates] discount and index curves, LGM numeraire, FX/EQ spots
        ──value (engine.pricing.cube)──► t=0 NPVs [T], NPV cube [S, D, T]
             every trade with its t=0 engine on each path; FixingManager; OptionWrapper
        ──exposure (engine.risk.counterparty.exposure)──► EPE, ENE, EE_B, EEE_B, EPE_B, EEPE_B, PFE, Basel
   Market ──Greeks (engine.risk.greeks.bump: bump; engine.risk.greeks.ad: AD)──► per trade
```

Every option runs with every other: the models differ only in the simulation, and the
engines and Greeks methods price whatever the simulation produced. What is not implemented
yet is refused before any work, naming the field (`engine.precision.policy`, `validate_trades`).

**History.** Until 2026-10-01 the Hull-White model was a second pipeline, chosen by passing
a `SimulationConfig` instead of a `Market`, with its own simulation, pricers and Greeks and
the defects listed in the closed ledger (I-42 to
I-47); it is now one model option of the configuration
(the configurable engine). Owner decisions
(2026-09-30, [compliance/decisions.md](../../compliance/decisions.md)): new models,
instruments and methods are added as options, and none that works is removed.

## The repository layout

```
JAX_Risk_Engine/
├── README.md                            Project pitch, status, quick start
├── pyproject.toml                        Package metadata, core deps, api/dev extras
├── requirements.txt                      Thin `-e .[api,dev]` wrapper around pyproject.toml
├── demos/                                Runnable end-to-end walkthroughs (see
│   ├── demo.py                            User Guide: Running the demos)
│   ├── demo_api.py                        - direct price_portfolio call, over the HTTP
│   ├── demo_structured.py                  API, and the HTTP API split into explicit
│   │                                       given-inputs/server-setup/server-inputs/
│   │                                       submit-and-print stages
│   ├── demo_profile_small.py             Same end-to-end path, sized so its profiler
│   │                                     trace is small enough to actually open
│   ├── demo_precision.py                 Market-risk VaR/ES at three precisions against
│   │                                     Monte Carlo noise
│   ├── demo_components.py                One engine module at a time, one section each
│   └── demo_scenarios.py                 The shared demo/test market and simulation
│                                         (dataclasses and their HTTP JSON)
├── docs/                                 Organized by topic (you are here)
├── ui/                                   The UI (uvicorn ui.app:app): the engine's API, the
│                                         portfolio routes (saved, and the dataset generator's)
│                                         and the page (static, no build step); a client of the API
├── benchmarks/                           The benchmark (benchmarks/comparison.py, a client of
│                                         POST /comparisons), the golden snapshot, the suite runner
├── dataset/                              The synthetic dataset generator (python -m dataset)
├── compliance/decisions.md             The owner's dated decisions on how the engine is
│                                         configured, and the differences from ORE
├── engine/                             Subpackages only (I-92; tests/test_import_layering.py),
│   │                                     each importing only the layers listed above it here
│   ├── __init__.py                       Enables jax_enable_x64 once, at import; no other code
│   ├── precision/                        The precision of a run:
│   │   ├── formats.py                    the format table, the only name -> dtype map
│   │   ├── policy.py                     Precision / StagePrecision and their validation
│   │   ├── storage.py                    store / load, the only casts between stages
│   │   ├── estimate.py                   the paired sample's estimators (means, quantiles)
│   │   ├── report.py                     PrecisionReport, on every result
│   │   ├── evidence.py                   the evidence table at run time (I-55): each
│   │   │                                 result's warnings for figures without a passing
│   │   │                                 row (evidence.json, generated)
│   │   └── products.py                   matmul: every matrix product, at its format's
│   │                                     precision, never the device's default
│   ├── solvers/
│   │   └── roots.py                      The root solver of every calibration and exercise
│   │                                     boundary (decision A-21): safeguarded Newton (the
│   │                                     default), which stops on convergence, or
│   │                                     bisection (the reference); implicit_root and
│   │                                     elementwise_root_tangent, a root's derivative
│   │                                     (a calibration's buckets' too)
│   ├── market_data/                      Today's market
│   │   ├── market.py                     Market, CurrencyMarket: curves per currency and
│   │   │                                 index, the ATM normal swaption matrix, FX and
│   │   │                                 equity spots
│   │   ├── curves.py                     ZeroCurve (linear zero, QuantLib's flat-forward
│   │   │                                 extrapolation) and DiscountCurve (log-linear,
│   │   │                                 batched): the curve primitives
│   │   └── day_counts.py                 The time axis (ACT/365) and the accrual day counts.
│   │                                     A leaf importing only ORE
│   ├── models/
│   │   ├── lgm.py                        LGM closed forms (piecewise-constant Sigma) in
│   │   │                                 both parametrizations: H, zeta, Hull-White zeta
│   │   ├── normal.py                     Increments of the normal distribution function, to
│   │   │                                 their own relative precision
│   │   ├── hull_white.py                 Bond options on the Hull-White model (the
│   │   │                                 Jamshidian engine's building block)
│   │   └── cam.py                        ORE's CrossAssetModel: per currency the LGM in
│   │                                     Hagan's or the Hull-White parametrization,
│   │                                     FX/EQ Black-Scholes, exact step moments, Cholesky
│   ├── instruments/                      The trade configs (what ORE's trade XML holds):
│   │   ├── _validation.py                id, date and field validators every config shares
│   │   ├── schedules.py                  ORE VanillaSwap construction, schedules, fixings
│   │   ├── swap.py, european_swaption.py,
│   │   │   bermudan_swaption.py,
│   │   │   american_swaption.py, treasury.py
│   ├── calibration/
│   │   ├── lgm.py                        ORE's LgmBuilder: SwaptionHelper baskets and the
│   │   │                                 bootstrap, batched over curves; every LGM
│   │   │                                 calibration (the standalone one retired, I-94)
│   │   ├── cam.py                        The CAM's IR calibration to CalibrationSwaptions
│   │   │                                 (either parametrization)
│   ├── market_simulation/
│   │   ├── config.py                     CamConfig/LgmConfig/HullWhiteConfig (ORE's
│   │   │                                 simulation.xml) and simulate(market, config)
│   │   ├── sobol.py                      Sobol normals and the Brownian bridge
│   │   ├── paths.py                      The jitted state evolution on every path
│   │   ├── scenario_market.py            Model-implied scenario curves per path and date,
│   │   │                                 the LGM numeraire, FX/EQ spots
│   │   └── sharding.py                   The scenario axis split across the host's devices
│   ├── pricing/                          ORE's pricing engines, and its ValuationEngine:
│   │   │                                 every trade with its t=0 engine, today and on
│   │   │                                 every path
│   │   ├── legs.py                       Swap legs: DiscountingSwapEngine, FixingManager,
│   │   │                                 paid flows, on any date and every path
│   │   ├── european.py                   BlackMultiLegOptionEngine (Bachelier), cash by
│   │   │                                 ParYieldCurve, the vol surface seen from a date
│   │   ├── jamshidian.py                 QuantLib's JamshidianSwaptionEngine on a
│   │   │                                 configured Hull-White model
│   │   ├── lgm_grid.py                   ORE's grid engine: the numeric LGM backward
│   │   │                                 induction every Bermudan/American is priced by
│   │   ├── bermudan.py                   Each Bermudan/American on its own calibrated LGM,
│   │   │                                 calibrated where ORE builds the trade and kept on
│   │   │                                 every path, as ORE keeps it (built_sigma)
│   │   ├── options.py                    OptionWrapper's exercise, physical and cash
│   │   ├── cube.py                       The valuation cube: value_portfolio / value_today
│   │   │                                 / value_on, validate_trades, bond legs
│   │   ├── context.py                    PricingContext: one date's curves, vols, fixings
│   │   └── config.py                     PricingConfig (engine per product), the LGM
│   │                                     engine settings, the Jamshidian model
│   ├── risk/                             One subpackage per kind, no module of its own
│   │   ├── greeks/
│   │   │   ├── price_functions.py        Each trade's t=0 price as a JAX function of its
│   │   │   │                             market curves -- shared by AD Greeks and market risk
│   │   │   ├── scenario_pnl.py           A trade's P&L under scenarios of that market, in
│   │   │   │                             batches -- the bump Greeks' shifts, market risk's
│   │   │   │                             shocks
│   │   │   ├── bump.py                   ORE's bump-and-revalue sensitivities, and Theta
│   │   │   └── ad.py                     AD Delta / Gamma / Vega (Theta shared)
│   │   ├── market/                       Short-horizon VaR/ES by full revaluation at t=0:
│   │   │   ├── factors.py                RateRiskFactors -- the market's curve pillars
│   │   │   ├── scenarios.py              Monte Carlo and historical shock scenarios
│   │   │   ├── revaluation.py            Every trade repriced under every scenario
│   │   │   ├── run.py                    MarketRiskRequest/Result, run_market_risk
│   │   │   └── var_es.py                 VaR / Expected Shortfall statistics (ORE's
│   │   │                                 RiskStatistics conventions)
│   │   └── counterparty/
│   │       └── exposure.py               EPE/ENE/EE_B/EEE_B/PFE over the simulated cube
│   │                                     (ORE's ExposureCalculator definitions)
│   ├── run/
│   │   ├── __init__.py                   The public surface: run, RunRequest and its
│   │   │                                 sections, price_portfolio, RunConfig and its parts
│   │   ├── run_request.py                RunRequest/RunRequestConfig/RunResult and run():
│   │   │                                 every analytic in one request (I-87), checked
│   │   │                                 before any work (validate_run)
│   │   ├── config.py                     RunConfig: price_portfolio's configuration
│   │   │                                 (simulation, pricing, Greeks, precision)
│   │   ├── request.py                    PortfolioRequest/PortfolioResult/price_portfolio
│   │   │                                 (unique trade ids)
│   │   ├── pipeline.py                   The pipeline: calibrate the CAM, simulate, value,
│   │   │                                 exposure, Greeks; validate_request
│   │   ├── identity.py                   The engine's identity on every result (who, revision,
│   │   │                                 source fingerprint, jax, jaxlib and ORE versions)
│   │   └── trace.py                      phase() -- the TraceAnnotation/named_scope pair
│   │                                     that labels each stage on a trace, and the phase
│   │                                     boundaries a cancelled run stops at
│   ├── ore/                              ORE as an engine (decision A-30): a run request with
│   │   │                                 engine "ore" computed by ORE, in the engine's result
│   │   ├── run.py                        validate, run and fingerprint a request for ORE
│   │   ├── inputs.py                     ORE's inputs as data (OreInputs), applied when run
│   │   ├── npv.py, market_risk.py,       ORE's NPV, historical simulation VaR and exposure
│   │   │   exposure.py                   analytics (the parity tests' oracles build on them)
│   └── api/                              FastAPI HTTP boundary -- TWO separate contracts
│       ├── app.py                        FastAPI app factory, mounting both routers
│       ├── routes.py                     /health, /version, /config/defaults; the run
│       │                                 request (async): POST /runs, GET /runs/{id}
│       │                                 (?wait=), its cancel and its artifact chunks; the
│       │                                 comparisons (POST /comparisons, ...)
│       ├── comparisons.py                One portfolio as variants on hosts of their backends,
│       │                                 compared against oracles (decision A-31)
│       ├── compare.py                    Two results' figures read against each other: exactly,
│       │                                 or by sampling error
│       ├── requests.py                   The run request and the wire forms it shares
│       │                                 (curves, precision); refuses unknown fields
│       ├── results.py                    The run's result, the precision report, status,
│       │                                 health
│       ├── artifacts.py                  Arrays by reference: chunked, hashed, trade order
│       ├── job_queue.py                  The durable SQLite job queue (idempotency, cancel,
│       │                                 retention) and the host's worker lock
│       ├── worker.py                     The engine worker (jax-risk-worker): one process
│       │                                 per host prices queued jobs; the opt-in XProf
│       │                                 hook and its trace summary (profiling.md)
│       ├── hosts.py                      A pod slice's worker set: process 0 shares each
│       │                                 job, cancel and outcome with every host (I-61)
│       └── supervisor.py                 Starts and restarts the worker from the API
└── tests/
    ├── conftest.py                       Shared pytest fixtures
    ├── support/                          Shared helpers: the shared portfolio and its ORE
    │                                     references (portfolio.py), ORE's LGM engine via
    │                                     OREApp (ore_lgm_oracle.py), the grid engine with
    │                                     an explicit model (lgm_engine.py), Greeks helpers
    ├── test_cam.py, test_curves.py,       Each piece of the pipeline against ORE/QuantLib,
    │   test_sobol.py, test_pricing.py, the path tests under both models
    │   test_ore_lgm_calibration.py,
    │   test_sensitivities.py, test_jamshidian.py
    ├── test_hull_white_model.py          The Hull-White model: calibration, and the
    │                                     regressions of the closed Hull-White defects
    ├── test_end_to_end.py                The Hull-White simulation's paths priced by
    │                                     QuantLib/ORE, NPV and VaR/ES compared
    ├── test_swap.py, test_*_swaption.py,  The trade configs and the grid engine
    │   test_treasury_instrument.py,
    │   test_trade_configs.py, test_trade_dates.py
    ├── test_ore_*.py                     The grid engine and calibration against ORE
    ├── test_portfolio_*.py,              price_portfolio end to end: wiring, gap-fix
    │   test_run_config.py,               regressions, the run configuration, scale,
    │   test_diverse_portfolio_e2e.py,    breadth, the shared portfolio vs ORE
    │   test_shared_portfolio.py
    ├── test_greeks*.py                   AD Greeks against finite differences and the
    │                                     bump method
    ├── test_market_risk*.py, test_var_es*.py, test_exposure.py
    ├── test_api*.py, test_engine_worker.py, test_profiling_and_jit.py
    ├── test_import_layering.py           No package imports a layer above it; no demo
    │                                     or test code in engine/ (I-65)
    └── test_demos.py, test_demo_scenarios.py
```

Every `engine/` subpackage has an `__init__.py`, so the whole thing is importable as
`engine.run`, `engine.pricing.cube`, `engine.risk.market.var_es` and so on from the
repository root — no path hacks required in application code or tests.

`pricing/lgm_grid.py` holds the backward-induction engine (state grid, Hagan's quadrature,
numeraire-deflated rollback as one operator per step, the level and each path's deviation)
every Bermudan and American is priced by, today and on the paths;
`AmericanSwaptionConfig` supplies ORE's American option times and exercise style. This
mirrors ORE's own design, where both exercise types run through the same numeric engine
(`QuantExt::NumericLgmMultiLegOptionEngine`) and differ only in their option times and in
which coupons an exercise enters (see
[American & Bermudan Swaptions](../instruments/american-bermudan-swaptions.md)).

## The shared foundation layer: `engine/market_data/` and `engine/models/`

`engine/models/lgm.py` is the single source of truth for the interest-rate model's
closed forms, in both of ORE's parametrizations: Hagan's (the LGM's own volatility α) and the
Hull-White adaptor's (α(t) = σ(t)e^{at}, with ζ and H to match), so the simulation, the
scenario curves, the numeraire and the calibration serve both models with one formula each;
`engine/models/cam.py` assembles them into ORE's cross-asset model.
`engine/market_data/curves.py` holds the curve primitives every stage reads,
`engine/market_data/day_counts.py` the time axis, and `engine/instruments/schedules.py` ORE
trade building. See
[Models & Trades](../reference/models-and-trades.md).

## `engine/calibration/`: fitting the volatility to market swaption quotes

A real trading desk calibrates a model's volatility to reproduce the market-quoted prices of
simpler, liquid options before pricing a more complex trade off it. `engine/calibration/`
does that step as ORE's `LgmBuilder` does: per currency for the cross-asset model
(`cam.py`, the CAM's `CalibrationSwaptions`, for the LGM or the Hull-White model) and per
Bermudan/American for its own engine (`lgm.py`, a co-terminal basket built from the
trade, calibrated where ORE builds the trade and kept on every path, or recalibrated on every
path as an option), each fit accepted or refused as ORE's builder accepts it. See
[Calibration](../reference/calibration.md).

Bermudan/American Vega exists because of it: "how much does this Bermudan's value change if
a market quote moves" is only a well-posed question once there is a market-quote-to-model
relationship to differentiate through (the AD method differentiates through the bootstrap;
the bump method recalibrates).

## The stages

Full field-level detail on every input/output is in the
[API Reference](../reference/api-reference.md); this section is about *why* the pieces are
shaped the way they are.

### Simulation (`engine/market_simulation/`)

**Input:** the `Market` and a `CamConfig` (dates, the model per currency, FX/equity
volatilities, correlations, samples, the simulation-market tenors). **Output:** a
`ScenarioMarket`: per path and date, each currency's discount curve and each index's
forwarding curve at the simulation tenors (ORE's `ScenarioSimMarket`), the LGM numeraire,
FX and equity spots. Exact discretization of ORE's cross-asset model, Sobol normals with a
Brownian bridge. See [Market Simulation](market-simulation.md).

### Valuation (`engine/pricing/`)

**Input:** the trades, the market and a `ScenarioMarket`, and the `PricingConfig`.
**Output:** every trade's value today and its `[Scenarios, Dates]` column of the cube, in the
reporting currency. Each trade is priced on each path by its t=0 engine, as ORE's
`ValuationEngine` does: swaps by discounting their legs with path fixings and paid flows
dropped (`legs.py`); Europeans by Bachelier on the market volatility seen from the date
(`european.py`) or Jamshidian on a configured Hull-White model (`jamshidian.py`);
Bermudans/Americans by the grid engine on the LGM calibrated to their own basket when ORE
builds the trade, on the simulation market of the as-of date, and kept, as ORE's exposure
simulation keeps it (`bermudan.py`); bonds by discounting their remaining flows. After an exercise, ORE's
`OptionWrapper` carries the swap entered (physical) or nothing (cash) (`options.py`).
ORE's own trade schedules come from `engine/instruments/schedules.py`, so "when does this swap
pay cash, and how much" is computed as a trading desk's software computes it.

### Exposure (`engine/risk/counterparty/exposure.py`)

**Input:** the cube, the numeraire paths and today's discount factors.
**Output:** ORE's exposure profile per date — EPE, ENE, EE_B, EEE_B, PFE — for the
netting set and for each trade. See [Exposure](../risk/exposure.md).

### Greeks (`engine/risk/greeks/bump.py`, `engine/risk/greeks/ad.py`)

**Bump** (the default, ORE's sensitivity analysis): every trade repriced on today's
sensitivity market with one curve tenor or volatility quote shifted, option models
recalibrated, and Theta on the market rolled one day; equal to ORE's sensitivity analytic. The
shifts are the scenarios of one batched revaluation per trade, market risk's
(`engine/risk/greeks/scenario_pnl.py`).
**AD** (`GreeksConfig.method="AD"`): the same keys on the same factors by automatic
differentiation of each trade's price on that sensitivity market as a function of its tenors'
zero rates and its volatility quotes (`engine/risk/greeks/price_functions.py`), a calibrated
option calibrating inside its price function (its derivatives the implicit function theorem's
on each helper's equation, the calibration's and the grid's in two programs): ORE's Greek as the
shift vanishes; Theta shared with the bump method. See
[Greeks](../risk/greeks.md).

### Market Risk (`engine/risk/market/`)

**Input:** trades, the `Market`, `ShockScenarios` (absolute moves of every curve pillar over
a short horizon), the `PricingConfig`. **Output:** the P&L of every trade under every
scenario, and its VaR/ES. It does not use the simulated cube. See
[Market Risk](../risk/market-risk.md).

```
   ShockScenarios     ┌─────────────────────────┐   [S, N] P&L   ┌──────────────────┐
   (Monte Carlo or ─► │ engine/risk/market/      │ ─────────────► │ engine/risk/      │ VaR_99,
   historical)        │ revaluation.py: every    │                │ market/var_es.py  │ ES_97.5, ...
   trades, Market ──► │ trade repriced at t=0    │                │ compute_risk_     │
                      │ under every shock        │                │ metrics()         │
                     └─────────────────────────┘                └──────────────────┘
```

### Risk Statistics (`engine/risk/market/var_es.py`)

**Input:** any cube shaped `[Scenarios, TimeSteps, Trades]` plus a baseline value. The
market-risk path passes its P&L sample as a one-date cube. **Output:** Value at Risk and
Expected Shortfall, one per requested confidence level, one per time step. It does not care
where the cube came from (`tests/test_var_es.py::TestRobustAcrossInstrumentSources` feeds it
a synthetic cube and a portfolio run's). See [Risk Statistics](../risk/var_es.md).

## The Public API

**The run request** (`engine/run/run_request.py`, I-87): `run(RunRequest(market, analytics,
portfolio, config))` runs any of the analytics `npv`, `exposure`, `sensitivities`,
`market_risk` and `calibration` with one configuration in sections that follow ORE's files, and
returns a `RunResult` holding each analytic's result and the engine's identity. It is the one way
in, over HTTP too (`POST /runs`); each analytic is the entry point below, or market risk's
(`run_market_risk`) or the calibration's (`calibrate_cam`), called as it is.

**Input:** a `PortfolioRequest` (`engine/run/request.py`): today's `Market`, a
heterogeneous list of trades (each with a unique `trade_id`), the `RunConfig`, the PFE
quantiles, and whether to compute Greeks and scenario risk.
**Output:** a `PortfolioResult`: today's values per trade and in total, the cube, the exposure
profiles, the Greeks, the trade ids, and the risk measure label.

`engine/run/request.py::price_portfolio` is the single entry point that ties every
stage together. Before any JAX work it refuses what it cannot price as specified (a trade
valued on another date than the market's, a curve the market lacks, an engine's refusal, a
precision the pipeline does not implement yet), naming the trade and the field. See
[The Portfolio Entry Point](../reference/portfolio-entrypoint.md).

`engine.run.run(RunRequest)` is the one way in for every analytic (I-87): `npv`, `exposure` and
`sensitivities` are one `price_portfolio`, `market_risk` is `run_market_risk`, `calibration` is
`calibrate_cam`, each the entry point's own call, after one check of the whole request
(`validate_run`). `engine/api/` puts it behind a FastAPI HTTP API — a thin transport layer, not a
second place orchestration logic lives. The request schema (`engine/api/requests.py`) mirrors the
run request field for field, converting to the dataclasses at the HTTP boundary; `engine.run` and
everything below it has no Pydantic/FastAPI dependency, so the engine does not require the
`api` extra as a plain Python library. See [HTTP API](../reference/http-api.md), including
why `POST /runs` returns a run id and is polled rather than blocking.

## Design principle: modules agree on shapes, not code

The stages agree on data, not on each other's internals: the scenario market is curves per
path and date, and every pricer reads only those curves (`DiscountCurve`, log discount
factors at tenor times), never the model that produced them. That is why the Hull-White
model needed no pricer of its own: the same pricers, unchanged, price its paths, and the
per-path ORE comparisons of `tests/test_pricing.py` run under both models.
`compute_risk_metrics()` likewise needs only *some* array shaped `[Scenarios, TimeSteps,
Trades]`.

## `demos/demo_scenarios.py`: shared example configurations

Every demo and many test files need *some* realistic market and simulation to run against.
`demos/demo_scenarios.py` centralizes them: `demo_market(currencies)` (USD and EUR on curves
rising from 3% to 5% and from 2% to 3.2%, with 6M forwarding curves and swaption
volatilities, the EURUSD spot and an equity) and `demo_simulation(model, ...)` (the
cross-asset simulation on it, with `model` `"HullWhite"` or `"LGM"` for every currency,
optionally calibrated), plus their HTTP JSON (`demo_market_json`, `demo_simulation_json`).
The market is sloped on purpose: a flat curve hides drift and convexity errors, which is how
the Hull-White model's old simulation hid a 4-9% bias (I-42).

The engine never imports it. The demos, run as scripts from `demos/`, import it as
`demo_scenarios`; the tests as `demos.demo_scenarios`. `tests/test_import_layering.py` keeps
`__main__` blocks and imports of `demos`/`tests` out of `engine/`
(I-65).

## ORE as a dependency

[ORE (Open Source Risk Engine)](https://www.opensourcerisk.org/) shows up in this codebase
in three roles, and it's important to keep them distinct:

1. **As a design reference.** Every formula in this engine was checked against ORE's actual
   behavior — either by reading ORE's own C++ source (`reference/ORE`) or Python bindings
   directly, or by running the installed `ORE` package in the test suite and comparing
   numbers. This is *validation*, not a runtime dependency.
2. **As a runtime dependency, for schedules and day counts.** Trade configs, the valuation
   layer and the calibration build ORE's own objects (`ORE.VanillaSwap` schedules, day
   counters, calendars, `SwaptionHelper` baskets) through `engine/instruments/schedules.py` and
   `engine/calibration/lgm.py`. This runs once per trade or basket, not once per path:
   schedule logic is fiddly, well tested in ORE, and not performance-critical. The
   simulation (`engine/market_simulation/`) and the risk statistics (`engine/risk/market/var_es.py`) are
   pure JAX/NumPy.

Pricing any real trade therefore needs ORE installed, as does whatever machine serves the
pricing endpoint.

3. **As an engine a run can choose** (decision A-30, `engine/ore`). A run request with
   `"engine": "ore"` is computed by ORE itself (its NPV, historical simulation VaR and exposure
   analytics), its result in the engine's format, so the comparison call (`POST /comparisons`,
   decision A-31) reads the engine against ORE figure by figure. The engine worker runs it in a
   child process: ORE sets process-wide state and holds Python's lock for a whole run. The parity
   tests' oracles build on the same translation.

## Adjustable precision

**Decisions (2026-10-01,** [compliance/decisions.md](../../compliance/decisions.md) **A-9 to
A-16, D-9).** Which precision each calculation needs is what the project studies, so precision
is part of the run configuration: any combination may be run, the default is float64
everywhere and carries ORE parity, and a combination not yet shown adequate for a figure
carries a warning (since 2026-10-11: the evidence table,
[compliance/precision-evidence.md](../../compliance/precision-evidence.md), I-55).

**The policy.** `engine.precision.Precision` (on `RunConfig.precision` and
`MarketRiskRequest.precision`) gives each adjustable stage a `StagePrecision` of three format
names:

```python
Precision(
    simulation=StagePrecision(storage, compute, accumulate),  # Sobol shocks, model states
    market=StagePrecision(...),                               # scenario curves, numeraire, FX
    pricing=StagePrecision(...),                              # path pricing and the cube it stores
    by_product={"bermudan_swaption": StagePrecision(...)},    # overrides pricing for a product
    by_trade={"swap-7": StagePrecision(...)},                 # overrides both for one trade
    rounding="nearest",                                       # or "stochastic", into a scaled format
    rounding_seed=0,                                          # the stochastic rounding's seed
    offset="block",                                           # or "none": a scaled format's block layout
    paired_fraction=0.0,                                      # share of paths also run at float64
)
Precision()                       # float64 everywhere (the default)
Precision.throughout("float32")   # every stage stored, computed and accumulated in float32
Precision.throughout("bfloat16")  # bfloat16 products and storage, float32 accumulation (2026-10-10)
```

The pricing stage is per trade (decision A-15): `Precision.precision_for(trade)`
is the one lookup, `by_trade[trade_id]`, else `by_product[product]`, else `pricing`, and both
the portfolio and the market-risk pipeline call it. A product is the name each trade config
carries (`SwapConfig.product == "swap"`, and so on: the HTTP `trade_type`s). An override that
names no trade of the run or no product is refused before any work. The simulation and the
scenario market are shared by every trade, so they have no overrides.

`storage` is the format a stage's output is kept in until the next stage reads it; `compute`
the format of its matrix products; `accumulate` the format those products accumulate in and
the rest of the stage runs in. The format names come from one table
(`engine/precision/formats.py`), which validation, the HTTP schema, storage and the products all
read. `storage` is an array format (`float64`, `float32`, and since 2026-10-02 `float16`,
`bfloat16`, `float8_e4m3fn`, `float8_e5m2`), since 2026-10-28 also one wider than `accumulate`,
which does not recover what the narrower arithmetic lost; `compute` any format of the
table, since 2026-10-10 the four below float32 and the product formats `tensorfloat32` and
`bfloat16_3x` too, and since 2026-10-11 each format's single pass, `<format>_1x`;
`accumulate` float32 or float64, and float32 under a compute format below
float32. Calibration, t=0 values, Greeks and every reduction over paths (exposure, VaR/ES) are
float64 by decision (A-10).

**Compute below float32** (2026-10-10, F-07). The path kernels are in
difference form: each value is a level no path depends on, computed in float64 (the model's
mean path; the market at the mean state; every flow valued off the level curves), plus each
path's deviation from it, joined in two terms of the accumulate format so each path is rounded
once by itself, and only the deviation enters a matrix product. The products are the Brownian bridge (its differencing folded into the matrix), the
simulation step on standardized state deviations, the scenario market's loadings on the state,
the legs' amounts times each path's discount-factor deviations, and the Jamshidian engine's
option sum. Each runs through `engine.precision.matmul` in the stage's `Arithmetic`: operands
rounded to the compute format's grid (scaled by a power of two per path and per column into its
range), accumulated in float32, natively where the device has units for the format, emulated
otherwise with the same numbers; the report names which (`PrecisionReport.products`). Each
product names the operand every path shares (the bridge's matrix, the step moments, the
loadings, the flows' values at the level), which below float32 is carried in two terms of the
format, stacked into the same product (2026-10-11, decision A-23): rounded once, its error would
be common to every path, a bias. The single pass is a compute format of its own,
`<format>_1x`. The
Bermudan/American induction is written so since 2026-10-13 (I-83): one rollback operator per
step and the cashflows' functions on the state grid, each shared by every path, applied to each
path's deviation from the induction on the level curves. Where no other path shares a model (the
level; a market-risk scenario of a recalibrated option) the rollback interpolates as ORE's does
(decision A-29): no product there, so it runs in the accumulate format.

**The cast points.** Only these read the policy; everything between them follows the dtype
of its inputs (kernels cast their own constant inputs, coupon tables, volatilities and
calibration baskets, to the dtype of the curves they are given):

| Stage boundary | Where | What happens |
|---|---|---|
| shocks, states | `engine.market_simulation.config.simulate` | normals generated in the simulation's accumulate format and bridged in its arithmetic, stored; states evolved in its arithmetic from the loaded shocks, stored |
| market | `simulate` | the scenario market built in the market's arithmetic from the states loaded at its accumulate format, returned stored at `market.storage`; its tenor grid and curve levels (no scenario axis) stay float64, as every level is |
| values | `engine.pricing.cube.value_portfolio` | per trade, at `precision_for(trade)`: the market loaded at its accumulate format (once per format), the trade priced in its arithmetic, its cube column stored at its `storage` |
| reductions | `engine.run.pipeline` | one stored trade column at a time loaded at float64, then standalone exposure and a running float64 netting sum; exact PFE on that sum; the paired sample stays columnar too. Only a requested `PortfolioResult.npv_cube` is assembled, after the reductions |
| market risk | `engine.risk.market.run_market_risk` | shifts rounded to the simulation's accumulate format and stored; per trade, the P&L as the deviation from its base value in its `precision_for(trade)` arithmetic, stored at its `storage`; VaR/ES in float64 |

For exposure without the output cube, pass `PortfolioRequest(..., include_npv_cube=False)`
in Python (`RunRequest(..., include_npv_cube=False)`) or `outputs: {"npv_cube": "none"}` over
HTTP. Python returns an empty `(0, 0, 0)` `npv_cube`; exposure, per-trade figures, exercise
decisions, precision reporting and `scenario_risk_available` retain their usual meaning. The
Python default remains `True`, and HTTP inline and artifact output still assemble a float64
cube. Working memory for the
exposure reductions scales with paths × dates, rather than paths × dates × trades, beside
the stored columns and scenario market. PFE still sorts all paths, without approximation.
Each trade's reductions finish before the next is decoded, without transferring path values
to the host. The accumulation kernel reuses its running sum's buffer and its compiled program
across trades of the same storage shape (I-105).

`store`/`load` (`engine/precision/storage.py`) are the only casts between stages, and the
pipeline stores through `Precision.store`, which adds the policy's rounding. For float64 and
float32 storing is a plain cast and storing at an array's own dtype returns it unchanged, so
the float64 default runs exactly the arithmetic it ran before the policy
existed.

**Storage below 32 bits** (2026-10-02). float16, bfloat16 and the two FP8 formats are stored
as a `Stored`: the values in the format and, per block of 32 consecutive scenarios (paths),
a float32 power-of-two scale that brings the block's largest magnitude to the format's
maximum, so FP8's 448 or float16's 65,504 never limits the range. A power of two scales
exactly; loading multiplies it back. Blocks run along the scenario axis, the axis multi-device
runs will shard. Values are rounded to the format's grid either to nearest or stochastically
(up or down in proportion to the distance, so the rounding has mean zero), with draws from
`Precision.rounding_seed` and the array's name in the run (`"shocks"`, `"values/<trade id>"`),
so a run reproduces and a trade's column rounds the same in a mixed run as alone. By default
(`Precision.offset="block"`, 2026-10-09) a concentrated block, one whose values all have one
sign and whose farthest from zero is at most three times its nearest, is stored as their
deviations from its midpoint, a float32 offset kept beside the scale, so the format's bits go
to the block's spread instead of its level: a bond's cube column near 1e6 with a spread near
1e4 kept about one bit of its spread in FP8 without it, and every path of a block rounded the
same way, a bias (I-75, closed). The deviations are
symmetric about zero, so nearest rounding moves as many up as down; no value changes sign; the
error bound is never worse than without an offset; and every other block (shocks, states, P&L,
an option's values reaching zero) is stored exactly as without one. `"none"`
stores the values themselves, the OCP MX layout. FP8 holds a column in an eighth of float64's
memory plus an eighth for the scales and, with offsets, another for the offsets. Compute stays
float32 or float64: `load` reads the stored values back at the next stage's compute dtype.
What each format costs in accuracy is measured by the storage harness
(`tests/support/precision_harness.py`).
Every run computes under JAX's strict dtype promotion (`engine.run.run`,
`engine.precision.enforcement`), under which any accidental float32/float64 mix is an error:
the run refuses it with `ImplicitPromotionError`, naming the operation and its source line,
rather than compute a value in a format its settings do not name. The mode is a per-job,
per-thread context, so a library user's own JAX code in the same process keeps its own mode.
Continuous integration also runs the fast tier, and weekly the slow tier, with strict
promotion for the whole process, which covers the entry points called directly.

**The paired sample and the report** (decision A-13). With `paired_fraction > 0`
the first paths (whole blocks of 32) are simulated and priced again at float64 throughout,
`engine.run.pipeline._paired_sample` (market risk: the first scenarios revalued). A
scrambled Sobol sequence's first points do not depend on the sample size and every kernel is
per path, so these are the paths a float64 run gives, bit for bit. Means (EPE, ENE) become
two-level estimates, the run's mean corrected by the paired paths' mean float64 difference
(`engine/precision/estimate.py`), so a precision bias becomes variance; quantiles (PFE, VaR,
ES) are measured on the pair, not corrected. Every result carries a `PrecisionReport`
(`engine/precision/report.py`): the policy, each trade's stage, the format of every stored
array and the devices, read from the arrays in the process that ran the job, and each
figure's estimate.

**The x64 flag.** JAX can create 64-bit arrays only while `jax_enable_x64` is on. The setting is
the process's default; JAX's `jax.enable_x64(...)` context changes it for the calling thread only,
until the block ends (jax 0.10.2). `engine` turns the default on once, when imported. A float32
stage is float32 because its arrays are float32, not because the flag is off; but with it on, one
array made without a type, or a helper that names float64, can widen part of a float32 run unseen.
So a run **none of whose precision settings names float64** (`Precision(profile="float32")`, with
pricing's products in any format) runs with the flag off, in its own thread only
(`engine.precision.run_formats`, I-130, decision A-22): no float64 value can exist in it.
`RunResult.numerics["float64_enabled"]` records it. Any other run keeps it on, and is protected by
strict promotion alone (`tests/test_engine_precision_profile.py`).

**Matrix products** (decision A-22). A product's precision is part of its compute
format. Left unstated, XLA picks the device's: TensorFloat-32 for a float32 product on an
NVIDIA GPU, bfloat16 passes on a TPU. So every matrix product of the engine's JAX code goes
through `engine.precision.matmul`, which states its operands' format's precision in the
program (full precision for float32 and float64); no process-wide setting is set or read, and
importing `engine` changes nothing but the x64 flag. A test traces the pipelines and fails on
a product without it ([coding style](coding-style.md#core-constraints)).

### Concurrency

`price_portfolio` may run on several threads at once: every precision is a dtype of the
run's own arrays, and the pipeline keeps no module-level state and never reads ORE's global
evaluation date (each trade carries its own, I-64). Until 2026-10-01 a lock serialized runs.

HTTP jobs (decision A-14) go through a durable SQLite job queue
(`engine/api/job_queue.py`) to one single-threaded engine worker process per host
(`engine/api/worker.py`). The API stores each request body as received; the worker parses it
as the route did, calls `engine.run.run`, as a Python caller does, and
stores the result document, so a job prices bit for bit as a direct call. Jobs run one at a
time in submission order: the worker owns every device on its host (the API server keeps its
own JAX on the CPU), splits each job's scenarios across them
(`engine/market_simulation/sharding.py`, I-61), runs deterministic GPU kernels and sends a GPU's
matrix products to cuBLAS (the XLA flags it adds to its own environment at start-up; decision
A-22, I-97), and keeps its compiled
programs, in memory and in JAX's persistent compilation cache on disk, so a repeated job
shape compiles nothing and a restarted worker reads its programs back. A failing job fails only its own row; a
worker that dies mid-job leaves it `interrupted` for the next worker to record. The API
starts and restarts the worker (`engine/api/supervisor.py`), never by fork (forking a process
that has initialized JAX hangs, I-33), unless `JAX_RISK_WORKER=external` leaves that to
systemd or a container. Until 1.8 a `ProcessPoolExecutor` ran jobs side by side, each worker
compiling its own programs and receiving the request pickled, its ORE dates frozen as text
(I-72). On a TPU pod slice (`jax-risk-worker --distributed`, `engine/api/hosts.py`) one worker
runs on every host and every host runs each job, SPMD: process 0 alone serves the queue and
broadcasts each job, each cancel and the end of each job, and the scenario axis spans every
host's devices; a failure of one host's stops the set, whose job process 0 runs again once.
See [HTTP API: Jobs](../reference/http-api.md#runs-the-queue-and-the-engine-worker).

### Below float32

Measured on this project's CPU backend (`jax==0.10.2`): `jnp.linalg.cholesky` and
`jax.scipy.stats.norm.ppf` have no kernel below float32, and computing the inverse normal CDF
in a low format overflows. Storage below float32 needs neither, since values are loaded to a
float32-or-wider compute dtype; compute below float32 needs the heavy kernels rewritten in
difference form with explicit accumulators.

## Typed configuration

Every module takes a Python `@dataclass` as its primary input — `Market` (and its
`CurrencyMarket`, `ZeroCurveConfig`, `SwaptionVolSurface`) for today's market, `CamConfig`
(with `LgmConfig`/`HullWhiteConfig`) for the simulation, `SwapConfig`, `SwaptionConfig`,
`BermudanSwaptionConfig`, `AmericanSwaptionConfig` and `BondConfig` for the trades,
`RunConfig` for the run, `PortfolioRequest` for the top-level entry point (see
[The Public API](#the-public-api)). This was a deliberate choice over passing plain
dictionaries: a typo in a
dictionary key silently produces a confusing error deep inside the pipeline, while a
typo in a dataclass field name fails immediately, at the point the config object is
constructed, with a clear Python error. It's also the shape the HTTP API's own Pydantic
schemas (`engine/api/requests.py`) mirror field-for-field and convert to/from at the HTTP
boundary — see [HTTP API](../reference/http-api.md).

## Testing philosophy

Every non-trivial formula in this codebase is tested two ways:

1. **Direct correctness checks** — e.g. "does the Brownian bridge matrix produce the
   exact covariance structure real Brownian motion should have?"
2. **Cross-checks against ORE itself** — the installed `ORE` Python package is used
   inside the test suite to build the same trade/curve/statistic using ORE's own code,
   and the two answers are compared numerically (typically to within `1e-6` relative
   tolerance, or exactly for things like VaR/ES where the formula involves no
   floating-point-sensitive steps like matrix decompositions).

See the [User Guide](../getting-started/user-guide.md#running-the-tests) for how to run these, and each
deep-dive doc's "Tested by" section for what's covered where.
