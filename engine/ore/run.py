"""
ORE as an engine (decision A-30): a run request with `engine: "ore"` computed by ORE itself, in
the engine's result format, so a run of ORE and a run of the engine are compared figure by figure
(`engine.api.comparisons`).

    validate(request)        refuse, by name, what ORE as an engine cannot run (no ORE work)
    run(request, threads)    the run: ORE's NPV, its historical simulation VaR, its exposure
    inputs_sha256(request)   the fingerprint of everything ORE is given for the request

**What ORE runs.** Whatever the engine would refuse ORE refuses too (`validate_run`), and then:

  - analytics `npv` (ORE's `NPV`), `market_risk` (its `HISTSIM_VAR` with trade P&L, and `NPV`
    for the base values) and `exposure` (its `EXPOSURE` and `PFE`, and `NPV`); `sensitivities` and
    `calibration` are the engine's alone;
  - the default precision (float64), on a CPU: ORE has no other;
  - the inputs `engine.ore.inputs.portfolio_inputs` expresses: one currency (USD, the reporting
    currency too), one Ibor index on the discount curve's pillars, Bachelier Europeans, one swap
    index for every calibration; for market risk, curves past every trade's last payment;
  - exposure: one PFE quantile and one replicate (ORE's run takes one of each), its cube when the
    request asks for it (ORE's NPV over its numeraire, times the numeraire: NPV, as the engine's);
    each option's exercise decisions (`outputs.exercised`) are the engine's alone.

**Market risk's scenarios.** ORE's historical simulation reads factor levels on consecutive TARGET
business days. Any scenario set, historical or Monte Carlo (drawn on the CPU from the request's
seed), is the history whose overlapping `horizon_days` moves are its shifts: today's levels on the
first `horizon_days` dates, then each scenario's shift added (`_levels`). ORE applies a level's
move, not the level, so its P&L is that of the request's shifts; the dates (business days before
the as-of date) only label the windows. At most `BATCH_SCENARIOS` scenarios go to one `OREApp`,
which indexes them by calendar date; a larger set runs in disjoint batches, the base values from
the first. VaR and ES are ORE's `RiskStatistics` of the portfolio P&L (decision X-12).

**Exposure's paths** are ORE's own (decision X-1): a run of ORE and one of the engine with the same
seed draw different paths, so their exposure differs by sampling.

ORE sets process-wide state (`engine.ore.inputs`), so `run` belongs in a process of its own: the
engine worker runs an ORE job in a child process (`engine.api.worker`). Everything here but `run`
does no ORE run.
"""
import dataclasses
import hashlib
from typing import List, Tuple

import numpy as np
import ORE

from engine.ore.exposure import NETTING_SET_PROFILE, OreXvaRun, _exposure_inputs, ore_xva_run, require_supported
from engine.ore.inputs import CCY, portfolio_inputs
from engine.ore.market_risk import business_days_before, historical_inputs, pnl_rows, require_within_pillars, \
    run_historical
from engine.ore.npv import ore_npv_run
from engine.precision import ExecutionPolicy, Precision
from engine.risk.counterparty.exposure import ExposureProfile
from engine.risk.market import MarketRiskResult
from engine.risk.market.scenarios import ShockScenarios, shock_scenarios
from engine.risk.market.var_es import ENGINE_RISK_MEASURE, quantile_label
from engine.run import PortfolioResult, RunRequest, RunResult, engine_identity
from engine.run.run_request import validate_run

#: The analytics ORE runs as an engine.
ANALYTICS = ("npv", "market_risk", "exposure")
#: The most scenarios one `OREApp` historical simulation takes: it indexes them by calendar date,
#: and QuantLib's dates end in 2199 (larger sets run in disjoint batches).
BATCH_SCENARIOS = 4096
#: The backends ORE runs on.
BACKENDS = ("default", "cpu")
#: ORE's name in a result's engine identity.
NAME = "ore"


def validate(request: RunRequest) -> None:
    """Refuse what ORE as an engine cannot run (see the module docstring), naming the section or
    field; no ORE run and no scenario drawn."""
    validate_run(request)
    others = [a for a in request.analytics if a not in ANALYTICS]
    if others:
        raise ValueError(f"analytics: ORE as an engine runs {list(ANALYTICS)}; {others} are the engine's alone "
                         f"(engine: 'jax')")
    precision = request.config.precision
    if precision.execution.backend not in BACKENDS or \
            precision != Precision(execution=ExecutionPolicy(backend=precision.execution.backend)):
        raise ValueError("config.precision: ORE computes in float64 alone, on a CPU: give the default precision, "
                         "and execution.backend 'cpu' or 'default'")
    if request.config.base_currency != CCY:
        raise ValueError(f"config.base_currency: ORE as an engine reports in {CCY} alone")
    if request.wants("npv", "exposure"):
        portfolio_inputs(request.market, request.portfolio, request.config.pricing, "ORE as an engine")
    if request.wants("market_risk"):
        require_within_pillars(request.market, request.portfolio, request.config.pricing)
    if request.wants("exposure"):
        config = request.config
        if len(config.exposure.pfe_quantiles) != 1:
            raise ValueError(f"config.exposure.pfe_quantiles: ORE's exposure run takes one quantile; got "
                             f"{list(config.exposure.pfe_quantiles)}")
        if config.simulation.replicates != 1:
            raise ValueError("config.simulation.replicates: ORE's exposure simulation is one sample (replicates 1)")
        require_supported(config.cam())
        _exposure_inputs(request.market, request.portfolio, config.cam(), config.pricing,
                         config.exposure.pfe_quantiles[0])


def run(request: RunRequest, threads: int = 1) -> RunResult:
    """`request` computed by ORE (see the module docstring), its trades split over `threads` of
    ORE's own (the same numbers as one). Raises `ValueError` naming a trade ORE refuses to build."""
    validate(request)
    fingerprints, portfolio, market_risk = [], None, None
    if request.wants("npv", "exposure"):
        portfolio = _portfolio(request, threads, fingerprints)
    if request.wants("market_risk"):
        market_risk = _market_risk(request, threads, fingerprints)
    return RunResult(request=request, engine=dataclasses.replace(engine_identity(), name=NAME), portfolio=portfolio,
                     market_risk=market_risk, numerics={"ore_threads": threads},
                     ore_inputs_sha256=_combined(fingerprints))


def inputs_sha256(request: RunRequest) -> str:
    """The fingerprint of everything ORE is given for `request` (`engine.ore.inputs.OreInputs.sha256`
    of each of its runs): equal fingerprints, the same inputs to the same ORE version. Builds the
    inputs without running ORE; a Monte Carlo scenario set is drawn (on the CPU)."""
    validate(request)
    fingerprints = []
    config = request.config
    if request.wants("npv", "exposure"):
        run = portfolio_inputs(request.market, request.portfolio, config.pricing, "ORE as an engine")
        run.parameters.insertAnalytic("NPV")
        fingerprints.append(run.parameters.sha256())
    if request.wants("exposure"):
        _, parameters = _exposure_inputs(request.market, request.portfolio, config.cam(), config.pricing,
                                         config.exposure.pfe_quantiles[0])
        parameters.setWriteScenarios(request.include_npv_cube)
        parameters.setWriteCube(request.include_npv_cube)
        fingerprints.append(parameters.sha256())
    if request.wants("market_risk"):
        _, batches = _batches(request)
        fingerprints += [historical_inputs(*batch.arguments, include_npv=batch.first).parameters.sha256()
                         for batch in batches]
    return _combined(fingerprints)


def _combined(fingerprints: List[str]) -> str:
    return hashlib.sha256(",".join(fingerprints).encode("ascii")).hexdigest()


# --- today's values and exposure ----------------------------------------------------------------

def _portfolio(request: RunRequest, threads: int, fingerprints: List[str]) -> PortfolioResult:
    config = request.config
    npv = ore_npv_run(request.market, request.portfolio, config.pricing, threads)
    if npv.refused:
        raise ValueError("; ".join(f"portfolio[{trade!r}]: ORE refuses to build it: {message}"
                                   for trade, message in npv.refused.items()))
    fingerprints.append(npv.inputs_sha256)
    ids = [t.trade_id for t in request.portfolio]
    values = [npv.npv[i] for i in ids]
    result = PortfolioResult(base_npv=float(sum(values)), npv_cube=None, base_npv_per_trade=values, trade_ids=ids,
                             scenario_risk_available=request.wants("exposure"))
    if not request.wants("exposure"):
        return result
    quantile = config.exposure.pfe_quantiles[0]
    ore = ore_xva_run(request.market, request.portfolio, config.cam(), config.pricing, quantile,
                      dumps=request.include_npv_cube, threads=threads)
    fingerprints.append(ore.inputs_sha256)
    return dataclasses.replace(
        result, exposure=_profile(ore.exposure[NETTING_SET_PROFILE], quantile),
        trade_exposures=[_profile(ore.exposure[i], quantile) for i in ids], measure=ENGINE_RISK_MEASURE,
        npv_cube=_cube(ore) if request.include_npv_cube else None)


def _profile(columns, quantile: float) -> ExposureProfile:
    """One of ORE's exposure reports as the engine's profile; `times` are ORE's own (its day count)."""
    as_array = lambda name: np.asarray(columns[name], dtype=np.float64)  # noqa: E731
    return ExposureProfile(times=as_array("Time"), epe=as_array("EPE"), ene=as_array("ENE"),
                           ee_b=as_array("BaselEE"), eee_b=as_array("BaselEEE"),
                           pfe={f"PFE_{quantile_label(quantile)}": as_array("PFE")},
                           epe_b=as_array("TimeWeightedBaselEPE"), eepe_b=as_array("TimeWeightedBaselEEPE"))


def _cube(ore: OreXvaRun) -> np.ndarray:
    """ORE's cube `[S, D, N]` (each NPV over the path's numeraire) as the engine's: NPV."""
    return ore.cube * ore.numeraire[:, :, None]


# --- market risk --------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class _Batch:
    """One `OREApp` historical simulation of a request's scenarios: `historical_inputs`'
    positional arguments, and whether it is the first (which values the trades today)."""
    arguments: Tuple
    first: bool
    scenarios: int


def _batches(request: RunRequest) -> Tuple[ShockScenarios, List[_Batch]]:
    """The request's scenarios, drawn, and ORE's historical simulations of them, at most
    `BATCH_SCENARIOS` each."""
    config = request.config.market_risk
    scenarios = shock_scenarios(config.scenarios)
    levels = _levels(scenarios)
    horizon, count = scenarios.horizon_days, scenarios.shifts.shape[0]
    tails = [1.0 - q for q in config.quantiles]
    batches = []
    for start in range(0, count, BATCH_SCENARIOS):
        stop = min(start + BATCH_SCENARIOS, count)
        history = levels[start:stop + horizon]
        dates = business_days_before(request.market.asof, len(history))
        batches.append(_Batch((request.market, scenarios.factors, request.portfolio, history, dates, horizon, tails,
                               request.config.pricing, True), start == 0, stop - start))
    return scenarios, batches


def _levels(scenarios: ShockScenarios) -> np.ndarray:
    """`[S + h, F]` factor levels whose overlapping `h`-day moves are the scenarios' shifts: today's
    levels on the first `h` dates, then level `i + h` = level `i` + shift `i`."""
    shifts, horizon = np.asarray(scenarios.shifts, dtype=np.float64), scenarios.horizon_days
    levels = np.empty((shifts.shape[0] + horizon, shifts.shape[1]))
    levels[:horizon] = scenarios.factors.base_rates()
    for i, shift in enumerate(shifts):
        levels[i + horizon] = levels[i] + shift
    return levels


def _market_risk(request: RunRequest, threads: int, fingerprints: List[str]) -> MarketRiskResult:
    config = request.config.market_risk
    ids = [t.trade_id for t in request.portfolio]
    parts, base = [], None
    scenarios, batches = _batches(request)
    for batch in batches:
        run = historical_inputs(*batch.arguments, include_npv=batch.first)
        fingerprints.append(run.parameters.sha256())
        reports = run_historical(run, True, include_npv=batch.first, threads=threads)
        rows = pnl_rows(reports["historical_PnL"])
        dates, horizon = batch.arguments[4], batch.arguments[5]
        windows = list(dict.fromkeys((d1, d2) for d1, d2, _, _ in rows))
        if windows != [(dates[i], dates[i + horizon]) for i in range(batch.scenarios)]:
            raise RuntimeError("ORE returned other scenario windows than it was given")
        by_trade = {(d1, d2, trade): value for d1, d2, trade, value in rows}
        if len(by_trade) != len(windows) * len(ids):
            raise RuntimeError("ORE returned missing or repeated trade P&L rows")
        parts.append(np.asarray([[by_trade[(d1, d2, trade)] for trade in ids] for d1, d2 in windows]))
        if batch.first:
            npv = dict(zip(reports["npv"]["TradeId"], reports["npv"]["NPV"]))
            base = [float(npv[trade]) for trade in ids]
    pnl = np.concatenate(parts)
    portfolio = pnl.sum(axis=1)
    statistics = ORE.RiskStatistics()
    statistics.add(ORE.DoubleVector(portfolio.tolist()))
    risk = {}
    for q in config.quantiles:
        risk[f"VaR_{quantile_label(q)}"] = statistics.valueAtRisk(q)
        risk[f"ES_{quantile_label(q)}"] = _expected_shortfall(statistics, q)
    return MarketRiskResult(
        base_npv=float(sum(base)), base_npv_per_trade=base, pnl=pnl, portfolio_pnl=portfolio, risk=risk,
        measure=scenarios.measure, source=scenarios.source, horizon_days=scenarios.horizon_days,
        num_scenarios=pnl.shape[0], risk_factors=scenarios.factors.labels(), base_currency=CCY,
        uncertainty={"method": "not computed by ORE"})


#: `RiskStatistics::expectedShortfall`'s refusal of an empty tail.
_EMPTY_TAIL = "no data below the target"


def _expected_shortfall(statistics, q: float) -> float:
    """ORE's expected shortfall at `q`, NaN where its tail is empty: ORE raises there, the engine
    gives NaN (`engine.risk.market.var_es.expected_shortfall`), and the result reads both alike."""
    try:
        return statistics.expectedShortfall(q)
    except RuntimeError as exc:
        if _EMPTY_TAIL not in str(exc):
            raise
        return float("nan")
