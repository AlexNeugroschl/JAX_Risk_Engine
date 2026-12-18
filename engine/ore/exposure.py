"""
ORE's exposure simulation of a portfolio, run in-process: ORE's exposure as an engine
(`engine.ore.run`), and the reference the engine's assembled simulation, NPV cube and exposure are
validated against (tests/test_ore_xva_parity.py; I-50; docs/internal/planning/details/
ore-parity-validation.md, layers L3 and L4, gate V-4).

One `OREApp` run of ORE's `EXPOSURE` and `PFE` analytics (`XvaAnalytic`) over in-memory inputs
(`engine.ore.inputs`): the engine's market and trades, ORE's `simulation.xml` written from the
engine's `CamConfig` (`simulation_xml`) and the engine's pricing configuration. What it returns
(`OreXvaRun`), the cube and the scenario dump only when asked (`dumps`):

  * ORE's NPV cube: each trade's value on every path and simulation date divided by the
    numeraire, in double precision (`XvaUseDoublePrecisionCubes`: ORE's default stores single
    precision, which would cap every comparison near 1e-7), and its `T0`: each trade's value
    on the simulation market of the as-of date;
  * ORE's scenario dump (`writeScenarios`): the numeraire and each simulated curve's discount
    factors at the simulation tenors, on every path and date;
  * ORE's exposure reports, per trade and for the one netting set (no collateral): EPE, ENE,
    PFE at one quantile, Basel EE and EEE, time-weighted Basel EPE and EEPE, from t=0.

The parity test reads the cross-asset model's state on each path back from the numeraire
(tests/support/ore_xva_oracle.py, gate V-4), so the engine can price on ORE's own paths (L3).

The simulation (`simulation_xml`): the engine's dates as a grid of day tenors with no calendar
and ACT/365 times (the engine's time axis), Sobol with a Brownian bridge (independent of the
engine's: decision X-1), the LGM measure and exact discretization; per currency ORE's `<LGM>`
with constant HullWhite reversion, the volatility `Hagan` (`LgmConfig`) or `HullWhite`
(`HullWhiteConfig`), constant or piecewise, or bootstrapped (`Calibration Bootstrap`, ORE's
time grid the basket's expiries) to the tenor basket at ATM; the simulation market's curves at
the configured tenors, log-linear, flat forward, and the swaption volatilities not simulated
but decayed (`ReactionToTimeDecay`). ORE values every trade with the engine's configured
engine, each built once on the simulation market of the as-of date: ORE's exposure simulation
never recalibrates an option's model (its `ValuationEngine` gets no model builders). The
calibrations' tolerances are the configuration's (`Tolerance`, `BootstrapTolerance`). One
currency, no FX or equity
(the two-currency end-to-end test is F-04); what the oracle cannot express is refused
by name.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import ORE

from engine.market_data.day_counts import TIME_AXIS_DAY_COUNTER
from engine.market_data.market import Market, SwaptionVolSurface
from engine.market_simulation.config import CamConfig, LgmConfig
from engine.models.lgm import Sigma
from engine.ore.inputs import (
    CCY, DISCOUNT_INDEX, NETTING_SET, netting_xml, portfolio_inputs, report_columns, sim_market_xml,
)
from engine.pricing.config import PricingConfig

#: ORE's exposure report columns the oracle returns, each from t=0.
EXPOSURE_COLUMNS = ("Time", "EPE", "ENE", "PFE", "BaselEE", "BaselEEE", "TimeWeightedBaselEPE",
                    "TimeWeightedBaselEEPE")
#: The key of the netting set's profile in `OreXvaRun.exposure`.
NETTING_SET_PROFILE = "netting_set"


@dataclass(frozen=True)
class OreXvaRun:
    """One ORE exposure simulation (see the module docstring). Trade axes follow `trade_ids`,
    the request's order; curve axes the simulation tenors. Without the dumps, `cube`, `t0`,
    `numeraire`, `discount` and `index` are None. `inputs_sha256` fingerprints ORE's inputs
    (`engine.ore.inputs.OreInputs.sha256`)."""
    trade_ids: Tuple[str, ...]
    dates: Tuple[ORE.Date, ...]
    times: np.ndarray                 # [D] ACT/365 from the as-of date
    exposure: Dict[str, Dict[str, np.ndarray]]  # trade id or NETTING_SET_PROFILE -> column -> [D + 1]
    inputs_sha256: str
    cube: Optional[np.ndarray] = None               # [S, D, N] NPV / numeraire
    t0: Optional[np.ndarray] = None                 # [N] NPV on the simulation market of the as-of date
    numeraire: Optional[np.ndarray] = None          # [S, D]
    discount: Optional[np.ndarray] = None           # [S, D, K] discount factors at the tenors
    index: Optional[Dict[str, np.ndarray]] = None   # index name -> [S, D, K]

    @property
    def num_paths(self) -> int:
        return self.cube.shape[0]


def _volatility_xml(lgm: LgmConfig) -> str:
    """ORE's `<Volatility>` block of one currency's model."""
    if lgm.calibrated:
        start = lgm.volatility.values[0] if isinstance(lgm.volatility, Sigma) else lgm.volatility
        param, times, values, calibrate = "Piecewise", "", repr(float(start)), "Y"
    elif isinstance(lgm.volatility, Sigma):
        param, calibrate = "Piecewise", "N"
        times = ", ".join(repr(float(t)) for t in np.asarray(lgm.volatility.times))
        values = ", ".join(repr(float(v)) for v in np.asarray(lgm.volatility.values))
    else:
        param, times, values, calibrate = "Constant", "", repr(float(lgm.volatility)), "N"
    return f"""<Volatility>
          <Calibrate>{calibrate}</Calibrate>
          <VolatilityType>{lgm.volatility_type}</VolatilityType>
          <ParamType>{param}</ParamType>
          <TimeGrid>{times}</TimeGrid>
          <InitialValue>{values}</InitialValue>
        </Volatility>"""


def simulation_xml(asof: ORE.Date, config: CamConfig, indices: Sequence[str], vols: SwaptionVolSurface) -> str:
    """ORE's `simulation.xml` (Parameters, CrossAssetModel, Market) for `config`."""
    lgm = config.ir[CCY]
    grid = ",".join(f"{d - asof}D" for d in config.dates)
    basket = (f"<Expiries>{','.join(lgm.calibration_expiries)}</Expiries><Terms>{','.join(lgm.calibration_terms)}"
              f"</Terms>") if lgm.calibrated else "<Expiries>1Y</Expiries><Terms>1Y</Terms>"
    market = sim_market_xml(config.curve_tenors, indices, vols, simulate_vols=False, vol_decay=config.swaption_vol_decay)
    return f"""<Simulation>
  <Parameters>
    <Grid>{grid}</Grid>
    <Calendar>NullCalendar</Calendar>
    <DayCounter>A365</DayCounter>
    <Sequence>SobolBrownianBridge</Sequence>
    <Scenario>Simple</Scenario>
    <Seed>{config.seed}</Seed>
    <Samples>{config.samples}</Samples>
    <Ordering>Steps</Ordering>
    <DirectionIntegers>JoeKuoD7</DirectionIntegers>
  </Parameters>
  <CrossAssetModel>
    <DomesticCcy>{CCY}</DomesticCcy>
    <Currencies><Currency>{CCY}</Currency></Currencies>
    <BootstrapTolerance>{config.bootstrap_tolerance!r}</BootstrapTolerance>
    <Measure>LGM</Measure>
    <Discretization>Exact</Discretization>
    <InterestRateModels>
      <LGM key="{CCY}">
        <CalibrationType>{"Bootstrap" if lgm.calibrated else "None"}</CalibrationType>
        {_volatility_xml(lgm)}
        <Reversion>
          <Calibrate>N</Calibrate>
          <ReversionType>HullWhite</ReversionType>
          <ParamType>Constant</ParamType>
          <TimeGrid/>
          <InitialValue>{float(lgm.reversion)!r}</InitialValue>
        </Reversion>
        <CalibrationSwaptions>{basket}<Strikes/></CalibrationSwaptions>
        <ParameterTransformation><ShiftHorizon>0.0</ShiftHorizon><Scaling>1.0</Scaling></ParameterTransformation>
      </LGM>
    </InterestRateModels>
    <ForeignExchangeModels/>
    <InstantaneousCorrelations/>
  </CrossAssetModel>
  {market}
</Simulation>"""


def require_supported(config: CamConfig) -> None:
    """Refuse a simulation ORE's exposure cannot run: another currency than `CCY`, FX, equity or
    correlations."""
    if set(config.ir) != {CCY} or config.fx_volatilities or config.equity_volatilities or config.correlations:
        raise NotImplementedError(f"ORE's exposure simulates {CCY} alone (no FX, equity or correlations); the "
                                  f"two-currency test is F-04")


def ore_xva_run(market: Market, trades: Sequence, simulation: CamConfig, pricing: PricingConfig = PricingConfig(),
                pfe_quantile: float = 0.95, *, dumps: bool = True, threads: int = 1) -> OreXvaRun:
    """ORE's exposure simulation of `trades` on `market` under `simulation` and `pricing` (see
    the module docstring), its trades split over `threads` of ORE's own; with `dumps`, its cube
    and scenario dump too. Raises `RuntimeError` with ORE's messages if a trade or the model fails
    to build."""
    run, parameters = _exposure_inputs(market, trades, simulation, pricing, pfe_quantile)
    parameters.setWriteScenarios(dumps)
    parameters.setWriteCube(dumps)
    trade_ids = [t.trade_id for t in trades]
    return run.run("scenario" if dumps else f"exposure_nettingset_{NETTING_SET}",
                   lambda app: _read(app, market.asof, simulation, trade_ids, dumps, parameters.sha256()),
                   threads=threads)


def _exposure_inputs(market: Market, trades: Sequence, simulation: CamConfig, pricing: PricingConfig,
                     pfe_quantile: float):
    """The inputs of ORE's `EXPOSURE` and `PFE` analytics, every report but the dumps."""
    require_supported(simulation)
    lgm = simulation.ir[CCY]
    run = portfolio_inputs(market, trades, pricing, "ORE's exposure", lgm.swap_index.index_tenor_months,
                           lgm.swap_index if lgm.calibrated else None)
    index, vols, engines, parameters = run.index, run.vols, run.engines, run.parameters
    sim = simulation_xml(market.asof, simulation, (index, DISCOUNT_INDEX), vols)
    parameters.setExposureSimMarketParams(sim)
    parameters.setScenarioGeneratorData(sim)
    parameters.setCrossAssetModelData(sim)
    parameters.setSimulationPricingEngine(engines)
    parameters.setNettingSetManager(netting_xml())
    parameters.setExposureBaseCurrency(CCY)
    parameters.setXvaBaseCurrency(CCY)
    parameters.setExposureObservationModel("Disable")
    parameters.setExposureProfiles(True)
    parameters.setExposureProfilesByTrade(True)
    parameters.setPfeQuantile(pfe_quantile)
    parameters.setXvaUseDoublePrecisionCubes(True)
    parameters.insertAnalytic("EXPOSURE")
    parameters.insertAnalytic("PFE")
    return run, parameters


def _read(app, asof: ORE.Date, simulation: CamConfig, trade_ids, dumps: bool, inputs_sha256: str) -> OreXvaRun:
    dates, samples = simulation.dates, simulation.samples
    exposure = {i: _profile(app, f"exposure_trade_{i}") for i in trade_ids}
    exposure[NETTING_SET_PROFILE] = _profile(app, f"exposure_nettingset_{NETTING_SET}")
    times = np.asarray([TIME_AXIS_DAY_COUNTER.yearFraction(asof, d) for d in dates])
    if not dumps:
        return OreXvaRun(trade_ids=tuple(trade_ids), dates=tuple(dates), times=times, exposure=exposure,
                         inputs_sha256=inputs_sha256)
    cube = app.getCube("cube")
    ore_ids = list(cube.ids())
    positions = [ore_ids.index(i) for i in trade_ids]
    values = np.asarray([[[cube.get(j, d, s, 0) for j in positions] for d in range(len(dates))]
                         for s in range(samples)])

    scenario = report_columns(app, "scenario")
    # ScenarioWriter: one row per path and date, path-major; paths are labelled from 1.
    labels = np.asarray(scenario["Scenario"], dtype=np.int64).reshape(samples, len(dates))
    if not np.array_equal(labels, np.broadcast_to(np.arange(1, samples + 1)[:, None], labels.shape)):
        raise RuntimeError("ORE's scenario dump is not one row per path and date, path-major")

    def curve(prefix):
        keys = sorted((k for k in scenario if k.startswith(prefix)), key=lambda k: int(k.rsplit("/", 1)[1]))
        return np.stack([scenario[k].reshape(samples, len(dates)) for k in keys], axis=-1)

    names = {k.split("/")[1] for k in scenario if k.startswith("IndexCurve/")}
    return OreXvaRun(trade_ids=tuple(trade_ids), dates=tuple(dates), times=times, exposure=exposure,
                     inputs_sha256=inputs_sha256, cube=values, t0=np.asarray([cube.getT0(j, 0) for j in positions]),
                     numeraire=scenario["Numeraire"].reshape(samples, len(dates)),
                     discount=curve(f"DiscountCurve/{CCY}/"), index={n: curve(f"IndexCurve/{n}/") for n in names})


def _profile(app, report: str) -> Dict[str, np.ndarray]:
    columns = report_columns(app, report)
    return {name: columns[name] for name in EXPOSURE_COLUMNS}
