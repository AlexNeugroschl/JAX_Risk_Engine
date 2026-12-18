"""
ORE's inputs built in memory, and an `OREApp` run over them in this process: the conventions,
curves, today's market configuration and pricing engines as XML strings, the trades as ORE's
trade XML, and the market data and fixings as ORE's text lines. Shared by ORE as an engine
(`engine.ore.run`: its NPV, `engine.ore.npv`; its market risk, `engine.ore.market_risk`; its
exposure, `engine.ore.exposure`) and by the parity tests' oracles (tests/support/ore_*.py); a
portfolio's inputs are built by `portfolio_inputs`, which refuses by name what they cannot express.

**ORE's inputs are data** (`OreInputs`): the `InputParameters` settings that decide a result,
recorded in order, with the files ORE reads (a market-risk run's scenarios), applied to ORE's
`InputParameters` only when run (`run_app`). So what ORE is given can be fingerprinted
(`OreInputs.sha256`): two runs with one fingerprint gave ORE the same inputs. How ORE runs (its
threads, results path and log) is not an input: `run_app` sets it.

One currency (`CCY`) with its discount curve, one Ibor index's forwarding curve and an ATM normal
swaption matrix: the market of the parity tests, of the shared portfolio
(tests/support/portfolio.py) and of the generated datasets.

What is built:
  * Trades: the engine's own trades, each leg's schedule passed as explicit `<Dates>` from the
    engine's booked `ORE` instrument (`trade_xml`), so ORE prices exactly the engine's
    coupons. The index is a convention-defined `USD-SIMINDEX-<tenor>` with `build_vanilla_swap`'s
    `SimIndex` terms (2 settlement days, TARGET, MF, no EOM, ACT/365), its tenor spelled as ORE
    spells it (`index_name`).
  * Curves: date-quoted continuous ACT/365 zero rates, linear in the zero rate, as the engine's
    `ZeroCurve`; pillars must be whole ACT/365 days from the as-of date (checked) and start at
    t=0. ORE's zero-curve build re-reads the t=0 rate as the rate at `t = 1e-4`
    (`YieldCurve::flattenPiecewiseCurve` reads `zeroRate(asof)`, which QuantLib's
    `YieldTermStructure::zeroRate` takes at `dt = 1e-4`), so a curve sloped in its first segment
    would be tilted there. The as-of quote handed to ORE is the one that rebuild maps onto the
    engine's t=0 rate (`_as_of_quote`, I-34): every curve, flat or sloped, is the engine's.
    Alternatively a curve is given as discount factors on dates, log-linear between them
    (`OreDiscountCurves`): how a simulated path's curves reach ORE.

Two inputs ORE requires that do not affect a price:
  * A swap index pair (`USD-CMS-1Y`/`USD-CMS-30Y`). `IrModelBuilder` takes the LGM term
    structure from the swap index's discounting curve and would otherwise fall back to a flat
    1%; it is mapped to the discount curve through `DISCOUNT_INDEX`.
  * An ATM swaption vol quote, read only when calibrating (`PLACEHOLDER_VOLS`).

Log file: `OREApp` needs a real log path and keeps the file open, so one scratch directory per
process is reused (`_scratch_dir`).

Global state: `OREApp` sets ORE's evaluation date (restored by `run_app`) and its process-wide
`InstrumentConventions` (no SWIG accessor to restore). So ORE as an engine runs in a process of
its own (`engine.api.worker`), never in the engine's.
"""
from __future__ import annotations

import functools
import gc
import hashlib
import json
import tempfile
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, TypeVar, Union

import numpy as np
import ORE

from engine.instruments.american_swaption import AmericanSwaptionConfig
from engine.instruments.bermudan_swaption import BermudanSwaptionConfig, underlying_swap as option_underlying
from engine.instruments.european_swaption import SwaptionConfig, underlying_swap as european_underlying
from engine.instruments.swap import SwapConfig, underlying_swap as swap_underlying
from engine.instruments.treasury import BondConfig
from engine.calibration.lgm import SwapIndexConventions
from engine.market_data.day_counts import resolve_accrual_day_count
from engine.market_data.market import Market, SwaptionVolSurface, index_name as market_index_name
from engine.models.lgm import Sigma
from engine.pricing.config import PricingConfig

CCY = "USD"
CURVE_ID = "SIMCURVE"
INDEX_CURVE_ID = "SIMINDEXCURVE"
#: An index whose forwarding curve is the discount curve: ORE's swap index curves name an
#: index for discounting, the LGM builder takes the model's term structure from it, and a
#: Treasury discounts on it (its `ReferenceCurveId`).
DISCOUNT_INDEX = f"{CCY}-SIMDISC-6M"
#: The vol quote used when a caller gives no surface (read only when calibrating).
PLACEHOLDER_VOLS = SwaptionVolSurface(option_tenors=("1Y",), swap_tenors=("1Y",), vols=((0.01,),))
#: QuantLib's `dt` in `YieldTermStructure::zeroRate` at t=0 (ql/termstructures/yieldtermstructure.cpp).
ZERO_RATE_DT = 1e-4
NETTING_SET = "NS"


@dataclass(frozen=True)
class OreDiscountCurves:
    """Discount and index curves as discount factors on dates after the as-of date,
    log-linear between them: how a simulated path's scenario curves reach ORE."""
    discount_dates: Sequence[ORE.Date]
    discount_factors: Sequence[float]
    index_dates: Sequence[ORE.Date]
    index_factors: Sequence[float]


@dataclass(frozen=True)
class OreCurves:
    """The curves of one ORE run: zero rates on `times` (the discount curve's, and the index's
    on the same pillars, the discount curve's if `index_rates` is None), or discount factors
    (`discount_factors`, which then replaces both)."""
    times: Sequence[float] = ()
    rates: Sequence[float] = ()
    index_rates: Optional[Sequence[float]] = None
    discount_factors: Optional[OreDiscountCurves] = None

    @property
    def separate_index_curve(self) -> bool:
        return self.index_rates is not None or self.discount_factors is not None


@functools.lru_cache(maxsize=1)
def _scratch_dir() -> str:
    return tempfile.mkdtemp(prefix="ore_oracle_")


def iso(d: ORE.Date) -> str:
    return f"{d.year():04d}-{d.month():02d}-{d.dayOfMonth():02d}"


def index_name(index_tenor_months: int) -> str:
    """ORE's name of the engine's index (`engine.market_data.market.index_name`). ORE files a
    convention under its index's own name, whose tenor is a normalized period: 12 months is `1Y`."""
    return f"{CCY}-SIMINDEX-{ORE.Period(index_tenor_months, ORE.Months).normalized()}"


def curve_dates(asof: ORE.Date, times: Sequence[float]) -> list:
    dates = []
    for t in times:
        days = round(t * 365)
        if abs(days / 365 - t) > 1e-12:
            raise ValueError(f"curve pillar {t} is not a whole number of ACT/365 days from the as-of date")
        dates.append(asof + days)
    return dates


def _as_of_quote(times: Sequence[float], rates: Sequence[float]) -> float:
    """The t=0 quote whose rebuilt rate at `ZERO_RATE_DT` (linear in the zero rate up to the
    first pillar after t=0) is the engine's t=0 rate (I-34)."""
    if times[0] != 0.0 or rates[0] == rates[1]:  # nothing to tilt: the quote as given, bit for bit
        return float(rates[0])
    t1, eps = float(times[1]), ZERO_RATE_DT
    return (float(rates[0]) - float(rates[1]) * eps / t1) / (1.0 - eps / t1)


def _number(value) -> str:
    """A float as ORE parses it: full precision, never `np.float64(...)`."""
    return repr(float(value))


# --- configuration ------------------------------------------------------------------------------

#: ORE's frequency name of a swap index's fixed tenor (`SwapIndexConventions.fixed_tenor`).
_FIXED_FREQUENCIES = {"1Y": "Annual", "6M": "Semiannual", "3M": "Quarterly", "1M": "Monthly"}


def conventions_xml(index: str, swap_index: SwapIndexConventions = SwapIndexConventions()) -> str:
    """The zero, Ibor and swap conventions; the swap index's fixed leg is `swap_index`'s, on
    `index` (the calibration helpers' conventions, `engine.calibration.lgm._helper`)."""
    if swap_index.fixed_tenor not in _FIXED_FREQUENCIES:
        raise NotImplementedError(f"the oracle's swap index fixed tenor is one of {list(_FIXED_FREQUENCIES)}; got "
                                  f"{swap_index.fixed_tenor!r}")
    return f"""<Conventions>
  <Zero>
    <Id>SIM-ZERO</Id>
    <TenorBased>false</TenorBased>
    <DayCounter>A365</DayCounter>
    <Compounding>Continuous</Compounding>
  </Zero>
  <IborIndex>
    <Id>{index}</Id>
    <FixingCalendar>TARGET</FixingCalendar>
    <DayCounter>A365</DayCounter>
    <SettlementDays>2</SettlementDays>
    <BusinessDayConvention>MF</BusinessDayConvention>
    <EndOfMonth>false</EndOfMonth>
  </IborIndex>
  <IborIndex>
    <Id>{DISCOUNT_INDEX}</Id>
    <FixingCalendar>TARGET</FixingCalendar>
    <DayCounter>A365</DayCounter>
    <SettlementDays>2</SettlementDays>
    <BusinessDayConvention>MF</BusinessDayConvention>
    <EndOfMonth>false</EndOfMonth>
  </IborIndex>
  <Swap>
    <Id>SIM-SWAP-CONVENTIONS</Id>
    <FixedCalendar>TARGET</FixedCalendar>
    <FixedFrequency>{_FIXED_FREQUENCIES[swap_index.fixed_tenor]}</FixedFrequency>
    <FixedConvention>MF</FixedConvention>
    <FixedDayCounter>{_day_counter_name(swap_index.fixed_day_counter)}</FixedDayCounter>
    <Index>{index}</Index>
  </Swap>
  <SwapIndex><Id>{CCY}-CMS-1Y</Id><Conventions>SIM-SWAP-CONVENTIONS</Conventions></SwapIndex>
  <SwapIndex><Id>{CCY}-CMS-30Y</Id><Conventions>SIM-SWAP-CONVENTIONS</Conventions></SwapIndex>
</Conventions>"""


def _yield_curve_xml(curve_id: str, asof: ORE.Date, times: Sequence[float]) -> str:
    quotes = "\n".join(
        f"          <Quote>ZERO/RATE/{CCY}/{curve_id}/A365/{iso(d)}</Quote>" for d in curve_dates(asof, times))
    return f"""    <YieldCurve>
      <CurveId>{curve_id}</CurveId>
      <CurveDescription>engine zero curve</CurveDescription>
      <Currency>{CCY}</Currency>
      <DiscountCurve/>
      <Segments>
        <Direct>
          <Type>Zero</Type>
          <Quotes>
{quotes}
          </Quotes>
          <Conventions>SIM-ZERO</Conventions>
        </Direct>
      </Segments>
      <InterpolationVariable>Zero</InterpolationVariable>
      <InterpolationMethod>Linear</InterpolationMethod>
      <YieldCurveDayCounter>A365</YieldCurveDayCounter>
      <Extrapolation>true</Extrapolation>
    </YieldCurve>"""


def _discount_curve_xml(curve_id: str, dates: Sequence[ORE.Date]) -> str:
    """A curve given by discount factors, log-linear between them (ORE keeps them as given
    when the interpolation variable is Discount): a simulated path's scenario curve."""
    quotes = "\n".join(f"          <Quote>DISCOUNT/RATE/{CCY}/{curve_id}/{iso(d)}</Quote>" for d in dates)
    return f"""    <YieldCurve>
      <CurveId>{curve_id}</CurveId>
      <CurveDescription>scenario curve</CurveDescription>
      <Currency>{CCY}</Currency>
      <DiscountCurve/>
      <Segments>
        <Direct>
          <Type>Discount</Type>
          <Quotes>
{quotes}
          </Quotes>
          <Conventions>SIM-ZERO</Conventions>
        </Direct>
      </Segments>
      <InterpolationVariable>Discount</InterpolationVariable>
      <InterpolationMethod>LogLinear</InterpolationMethod>
      <YieldCurveDayCounter>A365</YieldCurveDayCounter>
      <Extrapolation>true</Extrapolation>
    </YieldCurve>"""


def curveconfig_xml(asof: ORE.Date, curves: OreCurves, vols: SwaptionVolSurface) -> str:
    if curves.discount_factors is None:
        xml = _yield_curve_xml(CURVE_ID, asof, curves.times)
        if curves.separate_index_curve:
            xml += "\n" + _yield_curve_xml(INDEX_CURVE_ID, asof, curves.times)
    else:
        xml = (_discount_curve_xml(CURVE_ID, curves.discount_factors.discount_dates) + "\n"
               + _discount_curve_xml(INDEX_CURVE_ID, curves.discount_factors.index_dates))
    return f"""<CurveConfiguration>
  <YieldCurves>
{xml}
  </YieldCurves>
  <SwaptionVolatilities>
    <SwaptionVolatility>
      <CurveId>SIMVOL</CurveId>
      <CurveDescription>ATM normal swaption volatilities</CurveDescription>
      <Dimension>ATM</Dimension>
      <VolatilityType>Normal</VolatilityType>
      <Extrapolation>Flat</Extrapolation>
      <DayCounter>A365</DayCounter>
      <Calendar>TARGET</Calendar>
      <BusinessDayConvention>Following</BusinessDayConvention>
      <OptionTenors>{",".join(vols.option_tenors)}</OptionTenors>
      <SwapTenors>{",".join(vols.swap_tenors)}</SwapTenors>
      <ShortSwapIndexBase>{CCY}-CMS-1Y</ShortSwapIndexBase>
      <SwapIndexBase>{CCY}-CMS-30Y</SwapIndexBase>
    </SwaptionVolatility>
  </SwaptionVolatilities>
</CurveConfiguration>"""


def todaysmarket_xml(index: str, separate_index_curve: bool) -> str:
    index_curve = INDEX_CURVE_ID if separate_index_curve else CURVE_ID
    return f"""<TodaysMarket>
  <Configuration id="default">
    <DiscountingCurvesId>default</DiscountingCurvesId>
    <IndexForwardingCurvesId>default</IndexForwardingCurvesId>
    <SwapIndexCurvesId>default</SwapIndexCurvesId>
    <SwaptionVolatilitiesId>default</SwaptionVolatilitiesId>
  </Configuration>
  <DiscountingCurves id="default">
    <DiscountingCurve currency="{CCY}">Yield/{CCY}/{CURVE_ID}</DiscountingCurve>
  </DiscountingCurves>
  <IndexForwardingCurves id="default">
    <Index name="{index}">Yield/{CCY}/{index_curve}</Index>
    <Index name="{DISCOUNT_INDEX}">Yield/{CCY}/{CURVE_ID}</Index>
  </IndexForwardingCurves>
  <SwapIndexCurves id="default">
    <SwapIndex name="{CCY}-CMS-1Y"><Discounting>{DISCOUNT_INDEX}</Discounting></SwapIndex>
    <SwapIndex name="{CCY}-CMS-30Y"><Discounting>{DISCOUNT_INDEX}</Discounting></SwapIndex>
  </SwapIndexCurves>
  <SwaptionVolatilities id="default">
    <SwaptionVolatility currency="{CCY}">SwaptionVolatility/{CCY}/SIMVOL</SwaptionVolatility>
  </SwaptionVolatilities>
</TodaysMarket>"""


# --- pricing engines ----------------------------------------------------------------------------

@dataclass(frozen=True)
class OreCalibration:
    """ORE's LGM calibration settings (`LGMGridSwaptionEngineBuilder` model parameters).
    `method="None"` prices with the given volatility; `"Bootstrap"` calibrates a piecewise
    volatility to the trade's co-terminal basket (`strategy` `CoterminalATM` or
    `CoterminalDealStrike`), starting from it. `tolerance` is ORE's `Tolerance`: a calibration
    error not below it fails the trade's build (it does not change the calibration)."""
    method: str = "None"
    strategy: str = "None"
    tolerance: float = 1e-4


@dataclass(frozen=True)
class OreFdSolver:
    """ORE's FD solver (`LGMFDSwaptionEngineBuilder` -> `LgmFdSolver`) instead of the Grid
    solver the engine reproduces. Defaults are ORE's example American settings
    (Examples/Products/Input/pricingengine.xml)."""
    scheme: str = "Douglas"
    state_grid_points: int = 64
    time_steps_per_year: int = 24
    mesher_epsilon: float = 1e-4


@dataclass(frozen=True)
class OreLgmEngine:
    """ORE's LGM swaption engine and its model: the reversion and volatility (constant or a
    piecewise `Sigma`, mapped to `VolatilityTimes`/`Volatility` bucket for bucket), Hagan
    volatility with HullWhite (constant) reversion as `engine.models.lgm`, the calibration, the
    Grid solver's `nx`/`sx` (or ORE's FD solver), an American's exercise grid,
    `ShiftHorizon` and `ReferenceCalibrationGrid`."""
    reversion: float
    volatility: Union[float, Sigma]
    n_per_std: int
    std_devs: float
    exercise_time_steps_per_year: int = 24
    shift_horizon: float = 0.0
    reference_calibration_grid: str = "400,3M"
    calibration: OreCalibration = OreCalibration()
    fd_solver: Optional[OreFdSolver] = None

    @classmethod
    def of(cls, config) -> "OreLgmEngine":
        """The engine of an `engine.pricing.config.LgmSwaptionEngineConfig`."""
        strategy = config.strategy if config.calibration == "Bootstrap" else "None"
        return cls(config.reversion, config.volatility, config.n_per_std, config.std_devs,
                   config.exercise_time_steps_per_year, config.shift_horizon, config.reference_calibration_grid,
                   OreCalibration(config.calibration, strategy, config.bootstrap_tolerance))


def _volatility_parameters(volatility) -> str:
    if isinstance(volatility, Sigma):
        times = ",".join(_number(t) for t in np.asarray(volatility.times))
        values = ",".join(_number(v) for v in np.asarray(volatility.values))
    else:
        times, values = "", _number(volatility)
    return (f'<Parameter name="Volatility">{values}</Parameter>\n'
            f'      <Parameter name="VolatilityTimes">{times}</Parameter>')


def _solver_xml(engine: OreLgmEngine) -> str:
    if engine.fd_solver is None:
        return f"""<Engine>Grid</Engine>
    <EngineParameters>
      <Parameter name="sy">{engine.std_devs!r}</Parameter>
      <Parameter name="ny">{engine.n_per_std}</Parameter>
      <Parameter name="sx">{engine.std_devs!r}</Parameter>
      <Parameter name="nx">{engine.n_per_std}</Parameter>
    </EngineParameters>"""
    fd = engine.fd_solver
    return f"""<Engine>FD</Engine>
    <EngineParameters>
      <Parameter name="Scheme">{fd.scheme}</Parameter>
      <Parameter name="StateGridPoints">{fd.state_grid_points}</Parameter>
      <Parameter name="TimeStepsPerYear">{fd.time_steps_per_year}</Parameter>
      <Parameter name="MesherEpsilon">{fd.mesher_epsilon!r}</Parameter>
    </EngineParameters>"""


def _lgm_product_xml(engine: OreLgmEngine) -> str:
    calibration = engine.calibration
    return f"""
    <Model>LGM</Model>
    <ModelParameters>
      <Parameter name="Calibration">{calibration.method}</Parameter>
      <Parameter name="CalibrationStrategy">{calibration.strategy}</Parameter>
      <Parameter name="Reversion">{_number(engine.reversion)}</Parameter>
      <Parameter name="ReversionType">HullWhite</Parameter>
      {_volatility_parameters(engine.volatility)}
      <Parameter name="VolatilityType">Hagan</Parameter>
      <Parameter name="ShiftHorizon">{_number(engine.shift_horizon)}</Parameter>
      <Parameter name="Tolerance">{calibration.tolerance!r}</Parameter>
      <Parameter name="ExerciseTimeStepsPerYear">{engine.exercise_time_steps_per_year}</Parameter>
      <Parameter name="ReferenceCalibrationGrid">{engine.reference_calibration_grid}</Parameter>
    </ModelParameters>
    {_solver_xml(engine)}"""


def pricingengine_xml(bermudan: OreLgmEngine, american: Optional[OreLgmEngine] = None) -> str:
    """ORE's default engines (discounting swaps and bonds, Bachelier Europeans) and the LGM
    engine of Bermudans and Americans (`american` defaults to `bermudan`'s)."""
    return f"""<PricingEngines>
  <Product type="Swap">
    <Model>DiscountedCashflows</Model>
    <ModelParameters/>
    <Engine>DiscountingSwapEngine</Engine>
    <EngineParameters/>
  </Product>
  <Product type="EuropeanSwaption">
    <Model>BlackBachelier</Model>
    <ModelParameters/>
    <Engine>BlackBachelierSwaptionEngine</Engine>
    <EngineParameters/>
  </Product>
  <Product type="Bond">
    <Model>DiscountedCashflows</Model>
    <ModelParameters/>
    <Engine>DiscountingRiskyBondEngine</Engine>
    <EngineParameters><Parameter name="TimestepPeriod">6M</Parameter></EngineParameters>
  </Product>
  <Product type="BermudanSwaption">{_lgm_product_xml(bermudan)}
  </Product>
  <Product type="AmericanSwaption">{_lgm_product_xml(american or bermudan)}
  </Product>
</PricingEngines>"""


# --- trades -------------------------------------------------------------------------------------

def _schedule_xml(dates, calendar: str = "TARGET", convention: str = "MF") -> str:
    inner = "\n".join(f"              <Date>{iso(d)}</Date>" for d in dates)
    return f"""<ScheduleData>
            <Dates>
              <Calendar>{calendar}</Calendar>
              <Convention>{convention}</Convention>
              <Dates>
{inner}
              </Dates>
            </Dates>
          </ScheduleData>"""


def _leg_dates(leg, as_coupon) -> list:
    coupons = [as_coupon(cf) for cf in leg]
    return [coupons[0].accrualStartDate()] + [c.accrualEndDate() for c in coupons]


def _envelope() -> str:
    return (f"<Envelope><CounterParty>CP</CounterParty><NettingSetId>{NETTING_SET}</NettingSetId>"
            f"<AdditionalFields/></Envelope>")


def _legs_xml(swap, notional, fixed_rate, payer, floating_spread, index, day_counter="A365") -> str:
    """The fixed and floating legs of the engine's booked `ORE.VanillaSwap`, on its own dates."""
    return f"""<LegData>
        <LegType>Fixed</LegType>
        <Payer>{str(payer).lower()}</Payer>
        <Currency>{CCY}</Currency>
        <Notionals><Notional>{_number(notional)}</Notional></Notionals>
        <DayCounter>{day_counter}</DayCounter>
        <PaymentConvention>MF</PaymentConvention>
        <FixedLegData><Rates><Rate>{_number(fixed_rate)}</Rate></Rates></FixedLegData>
        {_schedule_xml(_leg_dates(swap.fixedLeg(), ORE.as_fixed_rate_coupon))}
      </LegData>
      <LegData>
        <LegType>Floating</LegType>
        <Payer>{str(not payer).lower()}</Payer>
        <Currency>{CCY}</Currency>
        <Notionals><Notional>{_number(notional)}</Notional></Notionals>
        <DayCounter>{day_counter}</DayCounter>
        <PaymentConvention>MF</PaymentConvention>
        <FloatingLegData>
          <Index>{index}</Index>
          <Spreads><Spread>{_number(floating_spread)}</Spread></Spreads>
          <IsInArrears>false</IsInArrears>
          <FixingDays>2</FixingDays>
        </FloatingLegData>
        {_schedule_xml(_leg_dates(swap.floatingLeg(), ORE.as_floating_rate_coupon))}
      </LegData>"""


def swaption_trade_xml(trade_id, swap, notional, fixed_rate, payer, floating_spread, index, style,
                       exercise_dates, mid_coupon_exercise=False, settlement="Physical", long_short="Long") -> str:
    """A swaption on the engine's underlying `swap`, `long_short` (ORE's `LongShort`) on a positive
    notional: `style` "European", "Bermudan" (one date per exercise) or "American" (the window's
    first and last day)."""
    exercise = "\n".join(f"          <ExerciseDate>{iso(d)}</ExerciseDate>" for d in exercise_dates)
    mid = "<MidCouponExercise>true</MidCouponExercise>" if mid_coupon_exercise else ""
    return f"""  <Trade id="{trade_id}">
    <TradeType>Swaption</TradeType>
    {_envelope()}
    <SwaptionData>
      <OptionData>
        <LongShort>{long_short}</LongShort>
        <OptionType>Call</OptionType>
        <Style>{style}</Style>
        <Settlement>{settlement}</Settlement>
        <PayOffAtExpiry>false</PayOffAtExpiry>
        {mid}
        <ExerciseDates>
{exercise}
        </ExerciseDates>
      </OptionData>
      {_legs_xml(swap, notional, fixed_rate, payer, floating_spread, index)}
    </SwaptionData>
  </Trade>"""


def _day_counter_name(name: str) -> str:
    """An engine accrual day count as ORE's parser names it."""
    return resolve_accrual_day_count(name).name()


def trade_xml(cfg) -> str:
    """One engine trade config as ORE's trade XML, its id the trade's."""
    index = index_name(cfg.index_tenor_months) if not isinstance(cfg, BondConfig) else None
    if isinstance(cfg, SwapConfig):
        return f"""  <Trade id="{cfg.trade_id}">
    <TradeType>Swap</TradeType>
    {_envelope()}
    <SwapData>
      {_legs_xml(swap_underlying(cfg), cfg.notional, cfg.fixed_rate, cfg.payer, cfg.floating_spread, index,
                 _day_counter_name(cfg.accrual_day_count))}
    </SwapData>
  </Trade>"""
    if isinstance(cfg, SwaptionConfig):
        return swaption_trade_xml(cfg.trade_id, european_underlying(cfg), cfg.notional, cfg.fixed_rate, cfg.payer,
                                  cfg.floating_spread, index, "European", [cfg.exercise_date],
                                  settlement=cfg.settlement, long_short=cfg.long_short)
    if isinstance(cfg, AmericanSwaptionConfig):
        return swaption_trade_xml(cfg.trade_id, option_underlying(cfg), cfg.notional, cfg.fixed_rate, cfg.payer,
                                  cfg.floating_spread, index, "American",
                                  [cfg.first_exercise_date, cfg.last_exercise_date], settlement=cfg.settlement,
                                  long_short=cfg.long_short)
    if isinstance(cfg, BermudanSwaptionConfig):
        return swaption_trade_xml(cfg.trade_id, option_underlying(cfg), cfg.notional, cfg.fixed_rate, cfg.payer,
                                  cfg.floating_spread, index, "Bermudan", cfg.exercise_dates, settlement=cfg.settlement,
                                  long_short=cfg.long_short)
    if isinstance(cfg, BondConfig) and (cfg.redemption_fraction == 1.0 or not cfg.coupon_schedule):
        periods = cfg.coupon_schedule
        if any(p.payment_date not in (None, p.end_date) for p in periods):
            raise NotImplementedError(f"bond {cfg.trade_id!r}: a payment date off the period end")
        # A bill: one period at a zero rate from its valuation date, its redemption discounted.
        dates = [periods[0].start_date] + [p.end_date for p in periods] if periods else \
            [cfg.evaluation_date, cfg.maturity_date]
        face = cfg.face_amount * (1.0 if periods else cfg.redemption_fraction)
        rate = cfg.coupon_rate if periods else 0.0
        return f"""  <Trade id="{cfg.trade_id}">
    <TradeType>Bond</TradeType>
    {_envelope()}
    <BondData>
      <IssuerId>TREASURY</IssuerId>
      <SecurityId>{cfg.trade_id}</SecurityId>
      <ReferenceCurveId>{DISCOUNT_INDEX}</ReferenceCurveId>
      <SettlementDays>0</SettlementDays>
      <Calendar>NullCalendar</Calendar>
      <IssueDate>{iso(dates[0])}</IssueDate>
      <LegData>
        <LegType>Fixed</LegType>
        <Payer>false</Payer>
        <Currency>{CCY}</Currency>
        <Notionals><Notional>{_number(face)}</Notional></Notionals>
        <DayCounter>{_day_counter_name(cfg.accrual_day_count)}</DayCounter>
        <PaymentConvention>Unadjusted</PaymentConvention>
        <FixedLegData><Rates><Rate>{_number(rate)}</Rate></Rates></FixedLegData>
        {_schedule_xml(dates, "NullCalendar", "Unadjusted")}
      </LegData>
    </BondData>
  </Trade>"""
    raise NotImplementedError(f"trade {cfg.trade_id!r} ({type(cfg).__name__}): the oracle builds swaps, swaptions, "
                              f"bills and coupon bonds redeemed at par")


def sim_market_xml(curve_tenors: Sequence[str], indices: Sequence[str], vols: SwaptionVolSurface,
                   simulate_vols: bool, vol_decay: str = "ForwardVariance", interpolation: str = "LogLinear",
                   extrapolation: str = "FlatFwd") -> str:
    """The `<Market>` of ORE's `simulation.xml` (`ScenarioSimMarketParameters`) on `CCY`: every
    curve at `curve_tenors`, by default log-linear in the discount factor and flat forward beyond
    (the engine's `DiscountCurve`; `LinearZero` and `FlatZero` is the engine's `ZeroCurve` between
    its pillars), the `indices`' forwarding curves, the swap indices discounting on
    `DISCOUNT_INDEX`, and the swaption volatilities at the surface's own expiries and terms,
    simulated (a risk factor: the sensitivity analysis bumps it) or decayed by `vol_decay`
    (`ReactionToTimeDecay`, the exposure simulation's)."""
    index_xml = "".join(f"<Index>{name}</Index>" for name in indices)
    return f"""<Market>
    <BaseCurrency>{CCY}</BaseCurrency>
    <Currencies><Currency>{CCY}</Currency></Currencies>
    <YieldCurves>
      <Configuration>
        <Tenors>{",".join(curve_tenors)}</Tenors>
        <Interpolation>{interpolation}</Interpolation>
        <Extrapolation>{extrapolation}</Extrapolation>
      </Configuration>
    </YieldCurves>
    <Indices>{index_xml}</Indices>
    <SwapIndices>
      <SwapIndex><Name>{CCY}-CMS-1Y</Name><DiscountingIndex>{DISCOUNT_INDEX}</DiscountingIndex></SwapIndex>
      <SwapIndex><Name>{CCY}-CMS-30Y</Name><DiscountingIndex>{DISCOUNT_INDEX}</DiscountingIndex></SwapIndex>
    </SwapIndices>
    <SwaptionVolatilities>
      <Simulate>{str(simulate_vols).lower()}</Simulate>
      <ReactionToTimeDecay>{vol_decay}</ReactionToTimeDecay>
      <Keys><Key>{CCY}</Key></Keys>
      <Expiries>{",".join(vols.option_tenors)}</Expiries>
      <Terms>{",".join(vols.swap_tenors)}</Terms>
    </SwaptionVolatilities>
    <AggregationScenarioDataCurrencies><Currency>{CCY}</Currency></AggregationScenarioDataCurrencies>
  </Market>"""


def portfolio_xml(trades: Iterable[str]) -> str:
    return "<Portfolio>\n" + "\n".join(trades) + "\n</Portfolio>"


def netting_xml() -> str:
    return (f"<NettingSetDefinitions><NettingSet><NettingSetId>{NETTING_SET}</NettingSetId>"
            f"<ActiveCSAFlag>false</ActiveCSAFlag></NettingSet></NettingSetDefinitions>")


# --- market data --------------------------------------------------------------------------------

def market_lines(asof: ORE.Date, curves: OreCurves, vols: SwaptionVolSurface) -> list:
    """ORE's market data lines: the curves' quotes (the as-of zero quote solved for, I-34) and
    the swaption volatilities."""
    stamp = iso(asof).replace("-", "")
    if curves.discount_factors is None:
        dates = curve_dates(asof, curves.times)

        def zero(curve_id, rates):
            quotes = [_as_of_quote(curves.times, rates)] + list(rates[1:])
            return [f"{stamp} ZERO/RATE/{CCY}/{curve_id}/A365/{iso(d)} {_number(r)}" for d, r in zip(dates, quotes)]

        lines = zero(CURVE_ID, curves.rates)
        if curves.separate_index_curve:
            lines += zero(INDEX_CURVE_ID, curves.index_rates)
    else:
        given = curves.discount_factors
        lines = [f"{stamp} DISCOUNT/RATE/{CCY}/{curve_id}/{iso(d)} {_number(v)}"
                 for curve_id, dates, values in ((CURVE_ID, given.discount_dates, given.discount_factors),
                                                 (INDEX_CURVE_ID, given.index_dates, given.index_factors))
                 for d, v in zip(dates, values)]
    return lines + [f"{stamp} SWAPTION/RATE_NVOL/{CCY}/{e}/{t}/ATM {_number(v)}"
                    for e, row in zip(vols.option_tenors, vols.vols) for t, v in zip(vols.swap_tenors, row)]


def fixing_lines(index: str, fixings: Optional[Mapping[ORE.Date, float]]) -> list:
    return [f"{iso(d).replace('-', '')} {index} {_number(r)}" for d, r in (fixings or {}).items()]


# --- the run ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class OreFile:
    """A file ORE reads, named in `OreInputs.files`: a setting given one is passed the path
    `run_app` writes the file to."""
    name: str


#: `InputParameters` settings that say how ORE runs rather than what it computes, which `run_app`
#: sets: they are not inputs, so they never move a fingerprint. ORE's threads split the trades
#: and give the same numbers as one (measured on market risk and exposure, 2026-12-17).
RUN_SETTINGS = ("setResultsPath", "setThreads")
#: The values a setting may be given, each of which reads the same in every process (`OreInputs.sha256`).
_SETTING_VALUES = (str, bool, int, float, OreFile, ORE.Period)


class OreInputs:
    """Everything one ORE run is given, as data (see the module docstring): the evaluation date,
    the market data and fixings lines, the `InputParameters` settings in the order made (each
    recorded by calling it on this object, as on `ORE.InputParameters`: `inputs.setPortfolio(xml)`),
    and the files those settings read (`file`)."""

    def __init__(self, asof: ORE.Date, market: Sequence[str] = (), fixings: Sequence[str] = ()):
        self.asof = asof
        self.market = tuple(market)
        self.fixings = tuple(fixings)
        self.files: Dict[str, str] = {}
        self._settings: List[Tuple[str, tuple]] = []

    def __getattr__(self, name: str):
        # Only for names this object lacks: ORE's settings, recorded.
        if name.startswith("_") or not (name.startswith("set") or name == "insertAnalytic") \
                or not hasattr(ORE.InputParameters, name):
            raise AttributeError(f"{name!r} is not a setting of ORE's InputParameters")
        if name in RUN_SETTINGS:
            raise AttributeError(f"{name} says how ORE runs, not what it computes: run_app sets it")

        def record(*args):
            unreadable = [a for a in args if not isinstance(a, _SETTING_VALUES)]
            if unreadable:
                raise TypeError(f"{name}: {unreadable!r} is not a value a fingerprint can read "
                                f"({', '.join(t.__name__ for t in _SETTING_VALUES)})")
            self._settings.append((name, args))
        return record

    @property
    def settings(self) -> Tuple[Tuple[str, tuple], ...]:
        return tuple(self._settings)

    def file(self, name: str, text: str) -> OreFile:
        """A file of `text` for a setting to read, as `OreFile(name)`."""
        self.files[name] = text
        return OreFile(name)

    def apply(self, parameters: "ORE.InputParameters", directory: Path) -> None:
        """Make every recorded setting on `parameters`, each file's path under `directory`, with
        forward slashes (ORE reads a Windows path's backslashes as escapes)."""
        for name, args in self._settings:
            getattr(parameters, name)(*((directory / a.name).as_posix() if isinstance(a, OreFile) else a for a in args))

    def sha256(self) -> str:
        """The fingerprint of what ORE is given: these inputs and ORE's version. Equal
        fingerprints, the same inputs to the same ORE."""
        document = {"ore": ORE.__version__, "asof": iso(self.asof), "market": self.market, "fixings": self.fixings,
                    "files": self.files,
                    "settings": [[name, [f"{type(a).__name__}:{a}" if isinstance(a, (ORE.Period, OreFile)) else repr(a)
                                         for a in args]] for name, args in self._settings]}
        canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def inputs(asof: ORE.Date, index: str, curves: OreCurves, vols: SwaptionVolSurface, engines: str,
           portfolio: str, swap_index: SwapIndexConventions = SwapIndexConventions(),
           fixings: Sequence[str] = ()) -> OreInputs:
    """The inputs every run shares, the market's lines from `curves` and `vols`; the caller adds
    its analytics."""
    parameters = OreInputs(asof, market_lines(asof, curves, vols), fixings)
    parameters.setAsOfDate(iso(asof))
    parameters.setBaseCurrency(CCY)
    parameters.setEntireMarket(True)
    parameters.setAllFixings(True)
    parameters.setBuildFailedTrades(False)
    parameters.setConventions(conventions_xml(index, swap_index))
    parameters.setCurveConfigs(curveconfig_xml(asof, curves, vols))
    parameters.setTodaysMarketParams(todaysmarket_xml(index, curves.separate_index_curve))
    parameters.setPricingEngine(engines)
    parameters.setPortfolio(portfolio)
    return parameters


#: ORE's log mask: alerts to notices (31), and with debug (63), which writes every LGM
#: calibration's helpers (`getCalibrationDetails`; tests/support/ore_calibration_replay.py).
LOG_MASK, DEBUG_LOG_MASK = 31, 63

_Read = TypeVar("_Read")


def run_app(inputs: OreInputs, required_report: str, read: Callable[["ORE.OREApp"], _Read], *,
            log_mask: int = LOG_MASK, threads: int = 1) -> _Read:
    """Run `OREApp` over `inputs`, its trades split over `threads` of ORE's own, and return
    `read(app)`: what the caller takes from the finished run (`reports`). Raises `RuntimeError`
    with ORE's errors and the log's alerts if `required_report` was not written. ORE's evaluation
    date is restored afterwards; `log_mask` is ORE's (`LOG_MASK`, `DEBUG_LOG_MASK`), and
    `log_lines` reads the log.

    The inputs' files are written to a directory removed after the run. ORE keeps a file open
    while an object reading it lives, and on Windows an open file's directory cannot be removed,
    so ORE's objects are released first, those a failure's traceback holds included (I-27): the
    failure is raised afterwards, its message and frames' code kept."""
    previous = ORE.Settings.instance().evaluationDate
    failure, result = None, None
    with tempfile.TemporaryDirectory() as directory:
        parameters = app = None
        try:
            for name, text in inputs.files.items():
                (Path(directory) / name).write_text(text, encoding="utf-8")
            parameters = ORE.InputParameters()
            parameters.setResultsPath(_scratch_dir())
            parameters.setThreads(threads)
            inputs.apply(parameters, Path(directory))
            ORE.Settings.instance().evaluationDate = inputs.asof
            app = ORE.OREApp(parameters, f"{_scratch_dir()}/log.txt", log_mask, False)
            app.run(ORE.StrVector(list(inputs.market)), ORE.StrVector(list(inputs.fixings)))
            if required_report not in app.getReportNames():
                alerts = [line.strip() for line in log_lines() if "ALERT" in line or "ERROR" in line]
                raise RuntimeError(f"ORE produced no {required_report} report:\n"
                                   + "\n".join(list(app.getErrors()) + alerts))
            result = read(app)
        except BaseException as error:
            failure = error
            _release_frames(error)
        finally:
            ORE.Settings.instance().evaluationDate = previous
            del app, parameters
            gc.collect()
    if failure is not None:
        raise failure
    return result


def _release_frames(error: BaseException) -> None:
    """Clear the local variables of the frames of `error`'s traceback and of its causes, which
    may hold ORE's objects (and through them an open file), keeping the traceback itself."""
    pending, seen = [error], set()
    while pending:
        current = pending.pop()
        if current is not None and id(current) not in seen:
            seen.add(id(current))
            traceback.clear_frames(current.__traceback__)
            pending.extend((current.__cause__, current.__context__))


def reports(*names: str) -> Callable[["ORE.OREApp"], Dict[str, dict]]:
    """A `run_app` reader of the reports `names`, each as `report_columns` gives it."""
    return lambda app: {name: report_columns(app, name) for name in names}


def log_lines() -> list:
    """The lines of the log of the last `OREApp` run in this process (each run rewrites it)."""
    with open(f"{_scratch_dir()}/log.txt", encoding="utf-8", errors="replace") as log:
        return log.read().splitlines()


def report_columns(app, name: str) -> dict:
    """An ORE report as `{column: values}`: real columns as float arrays, string columns as
    lists of strings, date columns as lists of `ORE.Date`; other column types are left out."""
    report = app.getReport(name)
    columns = {}
    readers = (lambda i: np.asarray(report.dataAsReal(i), dtype=np.float64),
               lambda i: [str(v) for v in report.dataAsString(i)],
               lambda i: list(report.dataAsDate(i)))
    for i in range(report.columns()):
        for read in readers:
            try:
                columns[report.header(i)] = read(i)
                break
            except RuntimeError:
                continue
    return columns


# --- a portfolio's run --------------------------------------------------------------------------

@dataclass(frozen=True)
class PortfolioInputs:
    """One currency's market and a portfolio as one ORE run's inputs (`portfolio_inputs`):
    `parameters` holds every input but the analytic's own, which the caller adds before `run`.
    `index` is ORE's name of the run's Ibor index, `market_index` the engine's."""
    asof: ORE.Date
    index: str
    market_index: str
    curves: OreCurves
    vols: SwaptionVolSurface
    engines: str
    swap_index: SwapIndexConventions
    parameters: OreInputs

    def run(self, required_report: str, read: Callable[["ORE.OREApp"], _Read], *, log_mask: int = LOG_MASK,
            threads: int = 1) -> _Read:
        """`run_app` over `parameters`."""
        return run_app(self.parameters, required_report, read, log_mask=log_mask, threads=threads)


def _option_engines(trades, pricing: PricingConfig):
    """The `LgmSwaptionEngineConfig` of each Bermudan/American in `trades`."""
    return [pricing.american if isinstance(t, AmericanSwaptionConfig) else pricing.bermudan
            for t in trades if isinstance(t, (BermudanSwaptionConfig, AmericanSwaptionConfig))]


def portfolio_inputs(market: Market, trades: Sequence, pricing: PricingConfig, oracle: str,
                     index_tenor_months: Optional[int] = None, swap_index: Optional[SwapIndexConventions] = None
                     ) -> PortfolioInputs:
    """`trades` on `market` priced by `pricing`'s engines, as ORE's inputs. What these inputs
    cannot express is refused by name (`NotImplementedError`, naming `oracle`): another
    currency than `CCY`; other than one Ibor index (of `index_tenor_months`, else the trades' one,
    else 6M) on the discount curve's pillars (the market's other index curves are left out: nothing
    in the run reads them); the `Jamshidian` European engine (ORE has no
    builder for it); and swap-index conventions that differ between the calibrated option
    engines, or from `swap_index` (the simulation model's, which ORE calibrates on the same swap
    index), or whose Ibor index is not the market's (ORE's calibration helpers are built on one
    swap index, on the market's index)."""
    if pricing.european != "Bachelier":
        raise NotImplementedError(f"{oracle} prices Europeans by ORE's Bachelier engine: ORE has no builder for "
                                  f"QuantLib's Jamshidian engine")
    if set(market.currencies) != {CCY}:
        raise NotImplementedError(f"{oracle}'s market is {CCY} alone (a second currency is F-04)")
    data = market.currency(CCY)
    if index_tenor_months is None:
        tenors = {t.index_tenor_months for t in trades if not isinstance(t, BondConfig)}
        if len(tenors) > 1:
            raise NotImplementedError(f"{oracle} prices trades on one Ibor index; got tenors {sorted(tenors)}")
        index_tenor_months = tenors.pop() if tenors else 6
    index, market_index = index_name(index_tenor_months), market_index_name(CCY, index_tenor_months)
    forwarding = market.index_curve(CCY, market_index)
    if list(forwarding.times) != list(data.discount_curve.times):
        raise NotImplementedError(f"{oracle}'s market is {CCY}'s discount curve and {market_index}'s, on one set of "
                                  f"pillars")
    calibrated = [e for e in _option_engines(trades, pricing) if e.calibrates]
    conventions = {e.swap_index for e in calibrated} | ({swap_index} if swap_index is not None else set())
    if len(conventions) > 1:
        raise NotImplementedError(f"{oracle} builds every calibration on one swap index; got {conventions}")
    if conventions:
        swap_index = conventions.pop()
        if swap_index.index_tenor_months != index_tenor_months:
            raise NotImplementedError(f"{oracle}'s swap index is on the trades' index {market_index}; got {swap_index}")
    else:
        swap_index = SwapIndexConventions()  # no helper reads it
    curves = OreCurves(data.discount_curve.times, data.discount_curve.rates, forwarding.rates)
    vols = data.swaption_vols
    engine_xml = pricingengine_xml(OreLgmEngine.of(pricing.bermudan), OreLgmEngine.of(pricing.american))
    fixings = [line for t in trades for line in fixing_lines(index, getattr(t, "fixings", None))]
    parameters = inputs(market.asof, index, curves, vols, engine_xml, portfolio_xml(trade_xml(t) for t in trades),
                        swap_index, fixings)
    return PortfolioInputs(market.asof, index, market_index, curves, vols, engine_xml, swap_index, parameters)
