"""
ORE's own market-risk analytic, run in-process: its historical simulation VaR (`HISTSIM_VAR`,
`HistoricalSimulationVarAnalytic`, OREAnalytics/orea/app/analytics/varanalytic.cpp) of a
portfolio over a history of the engine's risk factors, end to end: ORE's historical scenario
generator, its simulation market, its historical P&L generator (`HistoricalPnlGenerator`, the
valuation engine with the trades' model builders, so every calibrated option is recalibrated
under every scenario). ORE's market risk as an engine (`engine.ore.run`) and the reference the
engine's market risk is validated against (tests/support/ore_market_risk_oracle.py, I-116).

The inputs are `engine.ore.inputs.portfolio_inputs`' (the engine's market, trades and engines);
what this module adds (`historical_reports`):

  * **The simulation market** (`setHistVarSimMarketParams`): every curve at a tenor of one day
    and at each pillar of the engine's curves after t=0, linear in the zero rate, flat zero
    beyond the last (`LinearZero`, `FlatZero`), the swaption volatilities not simulated (held,
    as the engine holds them). Between its first tenor and its last pillar ORE's curve is then
    the engine's `ZeroCurve` itself (linear in the zero rate between pillars, and the one-day
    tenor on the first segment's line, so a curve sloped there reaches ORE unchanged); ORE's
    curve is flat in the first day, where no flow of a trade valued today lies. Beyond the last
    pillar the two differ: the engine continues every curve at its last instantaneous forward, as
    QuantLib does today's; ORE's simulation market at the last zero rate (`FlatZero`) or at the
    last segment's average forward (`FlatFwd`), neither its own rule for today. So the curves must
    reach past every trade's last payment, or the trade is refused.
  * **The scenarios** (`setScenarioReader`, a scenario file): on each history date each
    simulated curve's discount factors at the tenors, `exp(-z t)` with `z` the date's zero rate
    at the tenor's time, linear in the zero rate between the engine's pillars. ORE's return of a
    discount factor is logarithmic (`ReturnConfiguration`'s default), applied to its base
    scenario (`baseValue * exp(log(v2 / v1))`), so a scenario's zero-rate move at each tenor is
    the history's `z(d2) - z(d1)`: the engine's absolute pillar shift
    (`engine.risk.market.historical_scenarios`). The engine's one discount curve is ORE's two
    factors (`DiscountCurve/<ccy>` and the swap index's discounting `IndexCurve`, as in the
    sensitivity oracle), each given the same discount factors.
  * **The windows**: each history date `d1` and `d2 = TARGET.advance(d1, horizon business
    days)` (`HistoricalScenarioGenerator::setDates`, overlapping), so a history on consecutive
    TARGET business days gives the engine's overlapping moves `history[i + h] - history[i]`,
    in order. ORE's benchmark period names the windows' end dates.
  * **What is read**: with trade P&L, the `historical_PnL` report's P&L of each trade per window
    (`pnl_rows`); without, the portfolio's P&L and the `var` report (ORE writes the VaR report
    only without the trade-level P&L).

One currency, one Ibor index; what the inputs cannot express is refused by name.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import ORE

from engine.market_data.market import Market
from engine.ore.inputs import (
    CCY, DISCOUNT_INDEX, LOG_MASK, curve_dates, iso, portfolio_inputs, reports, sim_market_xml,
)
from engine.risk.market import RateRiskFactors

#: The calendar of the history and of ORE's windows (`mporCalendar`).
CALENDAR = ORE.TARGET()


def business_days_before(asof: ORE.Date, count: int) -> list:
    """`count` consecutive TARGET business days, the last before `asof`: a history's dates."""
    dates = [CALENDAR.advance(asof, ORE.Period(-1, ORE.Days))]
    while len(dates) < count:
        dates.insert(0, CALENDAR.advance(dates[0], ORE.Period(-1, ORE.Days)))
    return dates


def pnl_rows(report) -> list:
    """`(PLDate1, PLDate2, Portfolio, PLAmount)` of a `historical_PnL` report's rows over all risk
    classes and types (ORE repeats each window per risk group), in ORE's order."""
    return [(d1, d2, name, float(value)) for d1, d2, name, value, risk_class, risk_type in
            zip(report["PLDate1"], report["PLDate2"], report["Portfolio"], report["PLAmount"], report["RiskClass"],
                report["RiskType"]) if (risk_class, risk_type) == ("All", "All")]


def require_within_pillars(market: Market, trades, pricing):
    """`trades` on `market` as ORE's inputs (`portfolio_inputs`), refusing a trade that ends past
    the curves' last pillar (see the module docstring)."""
    run = portfolio_inputs(market, trades, pricing, "ORE's market risk")
    last = curve_dates(market.asof, run.curves.times)[-1]  # refuses a pillar that is not a whole number of days
    late = [t.trade_id for t in trades if CALENDAR.adjust(t.maturity_date) > last]
    if late:
        raise NotImplementedError(f"ORE's market risk prices within the curves' pillars, to {iso(last)}: past them "
                                  f"ORE's simulation market and today's differ; trades {late} end later")
    return run


def historical_inputs(market: Market, factors: RateRiskFactors, trades, levels: np.ndarray, dates,
                      horizon_days: int, tail_probabilities: Sequence[float], pricing, trade_pnl: bool, *,
                      include_npv: bool = False):
    """The `PortfolioInputs` of ORE's historical simulation of `trades` over the history `levels`
    of `factors` on `dates` (see the module docstring): with each trade's P&L (`trade_pnl`), else
    the portfolio's and the VaR report; with ORE's NPV of each trade (`include_npv`). A factor
    curve no trade reads is left out, as `portfolio_inputs` leaves it out of the market; one the
    trades read must be a factor."""
    run = require_within_pillars(market, trades, pricing)
    keys = {f"discount:{CCY}": (f"DiscountCurve/{CCY}", f"IndexCurve/{DISCOUNT_INDEX}"),
            f"index:{run.market_index}": (f"IndexCurve/{run.index}",)}
    curves = {name: factors.slice_of(factors.index_of(name)) for name in keys}
    pillars = np.asarray(run.curves.times, dtype=np.float64)
    key_days = [1] + [round(t * 365) for t in pillars[1:]]
    key_times = np.asarray(key_days, dtype=np.float64) / 365.0
    header = ["Date", "Scenario", "Numeraire"] + [f"{key}/{k}" for name in curves for key in keys[name]
                                                  for k in range(len(key_days))]
    lines = [",".join(header)]
    for date, row in zip(dates, levels):
        cells = [iso(date), "1", "1"]
        for name, pillar_rates in curves.items():
            zero = np.interp(key_times, pillars, row[pillar_rates])
            cells += [repr(float(v)) for _ in keys[name] for v in np.exp(-zero * key_times)]
        lines.append(",".join(cells))
    parameters = run.parameters
    market_xml = sim_market_xml([f"{d}D" for d in key_days], (run.index, DISCOUNT_INDEX), run.vols,
                                simulate_vols=False, interpolation="LinearZero", extrapolation="FlatZero")
    parameters.setHistVarSimMarketParams(f"<Simulation>{market_xml}</Simulation>")
    parameters.setBenchmarkVarPeriod(f"{iso(dates[horizon_days])},{iso(dates[-1])}")
    parameters.setMporDays(horizon_days)
    parameters.setMporCalendar("TARGET")
    parameters.setMporOverlappingPeriods(True)
    parameters.setVarQuantiles(",".join(repr(float(p)) for p in tail_probabilities))
    parameters.setIncludeExpectedShortfall(True)
    parameters.setTradePnl(trade_pnl)
    parameters.insertAnalytic("HISTSIM_VAR")
    if include_npv:
        parameters.insertAnalytic("NPV")
    # The scenarios as a file ORE reads. Given the text itself, ORE keeps it as its `scenarioFile`
    # parameter, whose path the analytic then asks the filesystem about: on Linux that fails on so
    # long a name ("File name too long").
    parameters.setScenarioReader(parameters.file("scenarios.csv", "\n".join(lines) + "\n"))
    return run


def historical_reports(market: Market, factors: RateRiskFactors, trades, levels: np.ndarray, dates,
                       horizon_days: int, tail_probabilities, pricing, trade_pnl: bool, *, include_npv: bool = False,
                       log_mask: int = LOG_MASK, threads: int = 1) -> dict:
    """ORE's reports of the historical simulation `historical_inputs` sets up, its trades split
    over `threads` of ORE's own: `historical_PnL`, and `var` without trade P&L, `npv` with
    `include_npv`."""
    run = historical_inputs(market, factors, trades, levels, dates, horizon_days, tail_probabilities, pricing,
                            trade_pnl, include_npv=include_npv)
    return run_historical(run, trade_pnl, include_npv=include_npv, log_mask=log_mask, threads=threads)


def run_historical(run, trade_pnl: bool, *, include_npv: bool = False, log_mask: int = LOG_MASK,
                   threads: int = 1) -> dict:
    """The reports of the historical simulation `run` (`historical_inputs`' with the same
    `trade_pnl` and `include_npv`), its trades split over `threads` of ORE's own."""
    names = ("historical_PnL",) + (() if trade_pnl else ("var",)) + (("npv",) if include_npv else ())
    return run.run("historical_PnL" if trade_pnl else "var", reports(*names), log_mask=log_mask, threads=threads)
