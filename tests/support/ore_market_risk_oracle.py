"""
ORE's own market-risk analytic, run in-process: its historical simulation VaR (`HISTSIM_VAR`,
`HistoricalSimulationVarAnalytic`, OREAnalytics/orea/app/analytics/varanalytic.cpp) of a
portfolio over a history of the engine's risk factors, end to end: ORE's historical scenario
generator, its simulation market, its historical P&L generator (`HistoricalPnlGenerator`, the
valuation engine with the trades' model builders, so every calibrated option is recalibrated
under every scenario) and its VaR report. The reference market risk is validated against
(tests/test_ore_parity_sweep.py; I-116).

Test tooling: ORE's market risk itself is `engine.ore.market_risk`'s (`historical_reports`); this
oracle runs it twice, since ORE writes the VaR report only without the trade-level P&L. The
trade-level run's `historical_PnL` report gives each trade's P&L per window; the portfolio run's
gives the portfolio P&L and the `var` report, ORE's `Quantile_<p>` (the P&L's quantile at tail
probability `p`: boost's right tail quantile of the P&L, `HistoricalSimulationVarCalculator::var`,
NaN where fewer than `1 / p` scenarios leave no scenario in the tail, the report then without a row
if no figure is defined) and `ExpectedShortfall_<p>` (the mean of the P&L at or below that
quantile).

**Two ORE estimators of a tail.** ORE's `RiskStatistics`, whose conventions the engine's VaR
and ES follow (`engine.risk.market.var_es`), and this report agree on the VaR scenario but not
on the expected shortfall: `RiskStatistics::expectedShortfall` averages the P&L strictly below
minus the VaR, the report the P&L at or below the quantile, the VaR scenario included
(historicalsimulationvar.cpp). The engine's ES is `RiskStatistics`' (decision X-12); the VaR
scenario is the same `floor(N p) + 1`-th smallest P&L in both unless `N p` is a whole number:
the report then reads the `(N p + 1)`-th, `RiskStatistics` its `ceil(N (1 - c))`-th, the one
below where `1 - c` rounds low in binary (c = 0.8, 0.9; measured 2026-10-18). The report's
quantile is the P&L itself, a gain included, where `RiskStatistics`' VaR floors it at zero.

One currency, one Ibor index; what the oracle cannot express is refused by name.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np
import ORE

from engine.market_data.market import Market
from engine.ore.inputs import DEBUG_LOG_MASK, iso, log_lines
from engine.ore.market_risk import CALENDAR, historical_reports, pnl_rows
from engine.pricing.config import PricingConfig
from engine.risk.market import RateRiskFactors


@dataclass(frozen=True)
class OreMarketRiskRun:
    """One ORE historical simulation VaR run (see the module docstring). Trade axes follow
    `trade_ids`, the request's order; scenario axes the windows, oldest first."""
    trade_ids: Tuple[str, ...]
    windows: Tuple[Tuple[ORE.Date, ORE.Date], ...]
    pnl: np.ndarray               # [S, N] each trade's P&L
    portfolio_pnl: np.ndarray     # [S]
    quantile: Dict[float, float]  # tail probability p -> ORE's Quantile_p of the portfolio P&L
    expected_shortfall: Dict[float, float]  # p -> ORE's ExpectedShortfall_p


def ore_market_risk_run(market: Market, trades: Sequence, history, dates: Sequence[ORE.Date], horizon_days: int,
                        tail_probabilities: Sequence[float], pricing: PricingConfig = PricingConfig()
                        ) -> OreMarketRiskRun:
    """ORE's historical simulation VaR of `trades` on `market` (see the module docstring).

    history: `[D, F]` the factors' levels on `dates`, in `RateRiskFactors.from_market(market)`'s
        vector order (the engine's), oldest first.
    dates: `D` consecutive TARGET business days.
    tail_probabilities: ORE's quantiles, e.g. 0.01 for a 99% VaR.

    Raises `RuntimeError` with ORE's messages if a trade or the market fails to build."""
    factors = RateRiskFactors.from_market(market)
    levels = np.asarray(history, dtype=np.float64)
    if levels.shape != (len(dates), factors.size):
        raise ValueError(f"history must be [{len(dates)}, {factors.size}]; got {levels.shape}")
    for previous, date in zip(dates, dates[1:]):
        if CALENDAR.advance(previous, ORE.Period(1, ORE.Days)) != date:
            raise ValueError(f"the history's dates must be consecutive TARGET business days; {iso(previous)} is "
                             f"followed by {iso(date)}")
    by_run = [historical_reports(market, factors, trades, levels, dates, horizon_days, tail_probabilities,
                                 pricing, trade_pnl)
              for trade_pnl in (True, False)]
    trade_run, portfolio_run = by_run
    rows = pnl_rows(trade_run["historical_PnL"])
    windows = tuple(dict.fromkeys((d1, d2) for d1, d2, _, _ in rows))
    by_trade = {(d1, d2, trade): value for d1, d2, trade, value in rows}
    ids = tuple(t.trade_id for t in trades)
    pnl = np.asarray([[by_trade[(d1, d2, trade)] for trade in ids] for d1, d2 in windows])
    portfolio = pnl_rows(portfolio_run["historical_PnL"])
    if [(d1, d2) for d1, d2, _, _ in portfolio] != list(windows):
        raise RuntimeError("ORE's trade-level and portfolio runs have different windows")
    var = portfolio_run["var"]
    row = [i for i, (c, t) in enumerate(zip(var["RiskClass"], var["RiskType"])) if (c, t) == ("All", "All")]
    if len(row) > 1:
        raise RuntimeError(f"ORE's var report has {len(row)} rows for all risk classes and types")
    # ORE writes no row when no requested figure is defined (each tail holding under one scenario).
    quantiles, shortfalls = {}, {}
    for column, values in var.items():
        for prefix, table in (("Quantile_", quantiles), ("ExpectedShortfall_", shortfalls)):
            if column.startswith(prefix):
                table[_probability(column[len(prefix):], tail_probabilities)] = \
                    float(values[row[0]]) if row else float("nan")
    return OreMarketRiskRun(ids, windows, pnl, np.asarray([v for _, _, _, v in portfolio]), quantiles, shortfalls)


def ore_trade_pnl_with_log(market: Market, trade, history, dates: Sequence[ORE.Date], horizon_days: int,
                           pricing: PricingConfig = PricingConfig()) -> Tuple[np.ndarray, list]:
    """One trade's P&L per window `[S]` from ORE's historical simulation of it alone (as
    `ore_market_risk_run`'s trade-level run, the windows in its order), and that run's log at
    ORE's debug level, which writes every LGM calibration's helpers
    (tests/support/ore_calibration_replay.py)."""
    levels = np.asarray(history, dtype=np.float64)
    reports = historical_reports(market, RateRiskFactors.from_market(market), [trade], levels, dates, horizon_days,
                                 [0.01], pricing, True, log_mask=DEBUG_LOG_MASK)
    rows = pnl_rows(reports["historical_PnL"])
    return np.asarray([value for _, _, name, value in rows if name == trade.trade_id]), log_lines()


def _probability(label: str, probabilities: Sequence[float]) -> float:
    """The requested probability ORE's column label (`std::to_string`, six decimals) names."""
    matches = [p for p in probabilities if abs(p - float(label)) < 5e-7]
    if len(matches) != 1:
        raise RuntimeError(f"ORE's column {label!r} names none of the requested probabilities {list(probabilities)}")
    return matches[0]
