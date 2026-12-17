"""
The engine's portfolio entry point: `PortfolioRequest` (trades, today's market, run
configuration, analytics) in, `PortfolioResult` (base NPVs, scenario cube, exposure, Greeks)
out, via `price_portfolio`.

Pure dataclasses and JAX; the HTTP layer (`engine/api/`) wraps these types.

Every model, engine, Greeks method and precision choice is in `request.config`, a `RunConfig`
(`engine.run.config`) whose defaults are ORE's. One pipeline prices every
configuration (`engine.run.pipeline`): the cross-asset model with each currency's
model (`config.simulation.ir`: the LGM by default, or Hull-White), then each trade on every path
with its configured engine, exercise and fixings as ORE handles them. Before 2026-10-01 the
Hull-White model was a second pipeline selected by passing a `SimulationConfig` as the market;
that shape is retired.

Concurrency: `price_portfolio` may be called from several threads at once. Every precision is
an explicit dtype of the run's own arrays (`engine.precision`) and `jax_enable_x64` is set for the
process once, when `engine` is imported (`engine.run.run` changes it for its own thread alone);
the pipeline keeps no module-level state and never reads ORE's global evaluation date (trades
carry their own, I-64). The lock that serialized runs while the flag was switched for the whole
process went on 2026-10-01.
"""
import dataclasses
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import jax

from engine.instruments.american_swaption import AmericanSwaptionConfig
from engine.instruments.bermudan_swaption import BermudanSwaptionConfig
from engine.instruments.european_swaption import SwaptionConfig
from engine.instruments.swap import SwapConfig
from engine.instruments.treasury import BondConfig
from engine.market_data.market import Market
from engine.precision import PrecisionReport
from engine.precision.diagnostics import collecting
from engine.pricing.cube import require_unique_ids
from engine.risk.counterparty.exposure import ExposureProfile
from engine.run.config import RunConfig

TradeConfig = Union[
    SwapConfig, SwaptionConfig, BermudanSwaptionConfig, AmericanSwaptionConfig, BondConfig,
]


@dataclass
class PortfolioRequest:
    """
    Input to `price_portfolio`.

    market: today's `Market` (curves per currency and index, swaption volatilities, FX and
        equity spots).
    trades: any mix of trade types, each valued on `market.asof` and named by its `trade_id`
        (unique in the portfolio, as ORE requires); results come back in this order.
    config: the run configuration (`RunConfig`): simulation and model per currency, engine
        per product, Greeks method and settings, precision per stage, reporting currency.
        The default is ORE's.
    pfe_quantiles: PFE quantiles for the exposure profiles.
    compute_greeks: also compute the Greeks per trade, by `config.greeks.method`.
    scenario_risk: whether to simulate and build `npv_cube` and the exposure profiles (needs
        `config.simulation`). Without it the result has an empty `npv_cube` and no exposure
        (absent, not zero), and `scenario_risk_available` says so.
    include_npv_cube: whether to assemble the float64 output cube (True by default).
        False keeps an empty `(0, 0, 0)` cube and still computes exposure and its precision
        report. This saves the full cube allocation; all reductions read stored columns.

    The cube is a multi-step risk-neutral simulation, used for exposure profiles
    (`engine.risk.counterparty.exposure`). Short-horizon VaR/ES is `engine.risk.market.run_market_risk`.
    """
    market: Market
    trades: List[TradeConfig]
    config: RunConfig = field(default_factory=RunConfig)
    pfe_quantiles: Sequence[float] = (0.95, 0.99)
    compute_greeks: bool = False
    scenario_risk: bool = True
    #: Materialize the float64 output cube. False returns an empty `(0, 0, 0)` array;
    #: exposure, exercise decisions and precision reports are still computed normally.
    #: The run request's `include_npv_cube` (HTTP `outputs.npv_cube: "none"`) is False's way in.
    include_npv_cube: bool = True

    def __post_init__(self):
        if not isinstance(self.market, Market):
            raise TypeError(f"market must be today's Market; got {type(self.market).__name__} (the Hull-White "
                            f"model is a HullWhiteConfig in config.simulation.ir, not a SimulationConfig market)")
        if not isinstance(self.config, RunConfig):
            raise TypeError(f"config must be a RunConfig; got {type(self.config).__name__}")
        require_unique_ids(self.trades)


@dataclass
class PortfolioResult:
    """Output of `price_portfolio`."""
    base_npv: float
    npv_cube: jax.Array                                   # [Scenarios, TimeSteps, Trades]
    #: The whole portfolio as one netting set, no collateral. `None` without scenario risk.
    exposure: Optional[ExposureProfile] = None
    #: Standalone exposure per trade, in request order. Empty without scenario risk.
    trade_exposures: List[ExposureProfile] = field(default_factory=list)
    greeks: Optional[Dict[int, Dict[str, jax.Array]]] = None  # trade index (in request.trades order) -> greeks dict
    warnings: List[str] = field(default_factory=list)
    # t=0 NPV per trade, in request order; `base_npv` is their sum.
    base_npv_per_trade: List[float] = field(default_factory=list)
    # Whether scenarios and exposure were computed (`scenario_risk`). The output cube may
    # independently be omitted (`include_npv_cube=False`). Without scenarios, `exposure`
    # is None and `npv_cube` has no time steps.
    scenario_risk_available: bool = True
    # The measure of the exposure figures: `ENGINE_RISK_MEASURE` (risk-neutral-pricing), or
    # None without scenario risk (I-11).
    measure: Optional[str] = None
    # Every trade's `trade_id`, in request order: the key of each per-trade figure (I-10).
    trade_ids: List[str] = field(default_factory=list)
    # The precision as run, read from the run's arrays: the policy, the realized formats, the
    # devices, and with a paired float64 sample each figure's estimate (I-12).
    precision: Optional[PrecisionReport] = None
    # Each option's exercise decisions, by trade id: `[Scenarios, TimeSteps]` bool, whether the
    # holder has exercised on the path on or before the date (ORE's `OptionWrapper`,
    # `engine.pricing.options.wrap`). Empty without scenario risk. A precision policy can flip
    # them; the precision harness measures the share each format flips (decision A-24).
    exercised: Dict[str, jax.Array] = field(default_factory=dict)


def price_portfolio(request: PortfolioRequest) -> PortfolioResult:
    """Price a `PortfolioRequest` (`engine.run.pipeline.price_on_market`): validate
    the configuration and trades before any JAX work, calibrate and simulate the cross-asset
    model, value every trade today and on every path, build the exposure profiles, and
    optionally the Greeks. The result carries the trades' ids."""
    from engine.run.pipeline import validate_request
    execution = validate_request(request, execution=True)
    return _price_portfolio(request, execution)


def _price_portfolio(request, execution):
    """The pipeline's run, with its products' range counts in the precision report when a stage
    asks for them (`engine.precision.diagnostics`)."""
    from engine.run.pipeline import _price_on_market
    with collecting(request.config.precision.counts_ranges) as ranges:
        result = _price_on_market(request, execution)
    if ranges is not None and result.precision is not None:
        result.precision = dataclasses.replace(result.precision, product_ranges=ranges.counts)
    result.trade_ids = [cfg.trade_id for cfg in request.trades]
    return result
