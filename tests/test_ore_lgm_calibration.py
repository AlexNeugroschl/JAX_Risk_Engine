"""
ORE's LGM calibration (`engine.calibration.lgm`) against ORE.

  * Helper market values against QuantLib's own `SwaptionHelper.marketValue()`: tenor- and
    date-based helpers, ATM and deal strikes, on a sloped two-curve market.
  * Helper model values against `AnalyticLgmSwaptionEngine::calculate`'s sum written out term by
    term; the engine's form of it keeps a cheap helper's digits in float32 (I-131).
  * The bootstrap reprices every helper: model value = market value.
  * End to end (I-47): a Bermudan calibrated to its co-terminal basket and priced on the grid
    equals ORE's `LGMGridSwaptionEngineBuilder` with `Calibration=Bootstrap` -- ORE builds
    the basket, calibrates its own LGM (`AnalyticLgmSwaptionEngine`, proRata spread mapping)
    and prices, through the in-process OREApp oracle. `CoterminalATM` and
    `CoterminalDealStrike`, including a strike far enough out of the money that ORE's
    fallback rule 1 moves it.
  * Batched curves (one per path) calibrate exactly as one curve at a time.

AnalyticLgmSwaptionEngine has no Python constructor, so against ORE itself the model value is
checked through the end-to-end NPV, where any error in it moves the calibrated volatility and the price.
"""
import dataclasses

import jax.numpy as jnp
import numpy as np
import ORE
import pytest
from scipy.optimize import brentq
from scipy.stats import norm

from engine.calibration.lgm import (
    SwapIndexConventions, _corrections, _legs, basket_vols, bootstrap_sigma, build_basket, market_price, price_pair,
)
from engine.instruments.bermudan_swaption import (
    BermudanSwaptionConfig, underlying_swap, exercisable_dates,
)
from engine.instruments.schedules import ibor_index
from engine.market_data.curves import DiscountCurve, ZeroCurve, log_discount
from engine.market_data.day_counts import TIME_AXIS_DAY_COUNTER as DC
from engine.market_data.market import SwaptionVolSurface, ZeroCurveConfig
from engine.models.lgm import H, Sigma
from engine.pricing.config import LgmSwaptionEngineConfig, PricingConfig
from tests.support.lgm_engine import grid_npv
from tests.support.ore_lgm_oracle import OreCalibration, ore_lgm_swaption_npv
from tests.support.ore_parity_matrix import cells

ASOF = ORE.Date(30, 7, 2026)
PILLARS = [0.0, 1.0, 2.0, 5.0, 10.0, 30.0]
# Flat to the first non-zero pillar, as written before the oracle's fix of I-34 (no longer needed).
DISC_RATES = [0.02, 0.02, 0.025, 0.03, 0.035, 0.04]
INDEX_RATES = [0.025, 0.025, 0.031, 0.036, 0.04, 0.044]
VOLS = SwaptionVolSurface(
    ("1Y", "2Y", "3Y", "5Y", "10Y"), ("1Y", "2Y", "5Y", "10Y"),
    ((0.0080, 0.0085, 0.0090, 0.0092), (0.0085, 0.0088, 0.0091, 0.0093), (0.0088, 0.0090, 0.0092, 0.0094),
     (0.0090, 0.0092, 0.0093, 0.0095), (0.0092, 0.0093, 0.0094, 0.0096)))
REVERSION = 0.03


def _curve(rates):
    return ZeroCurve.from_config(ZeroCurveConfig(PILLARS, rates))


def _ore_handle(rates):
    handle = ORE.YieldTermStructureHandle(ORE.ZeroCurve([ASOF + round(t * 365) for t in PILLARS], rates, DC))
    handle.enableExtrapolation()
    return handle


def _ore_helper(expiry, term, vol, strike=None):
    ORE.Settings.instance().evaluationDate = ASOF
    index = ibor_index(6, _ore_handle(INDEX_RATES))
    return ORE.SwaptionHelper(
        expiry, term, ORE.QuoteHandle(ORE.SimpleQuote(vol)), index, ORE.Period("1Y"), DC, DC,
        _ore_handle(DISC_RATES), ORE.BlackCalibrationHelper.RelativePriceError,
        ORE.nullDouble() if strike is None else strike, 1.0, ORE.Normal)


@pytest.mark.parametrize("expiry, term", [("1Y", "9Y"), ("2Y", "8Y"), ("5Y", "5Y"), ("6M", "18M")])
@pytest.mark.parametrize("strike", [None, 0.02, 0.05], ids=["atm", "receiver-otm", "payer-otm"])
def test_tenor_helper_market_value_equals_quantlib(expiry, term, strike):
    """QuantLib's bare helper takes a strike as given; ORE's fallback band (applied by the
    engine) is tested end to end below, so strikes beyond it are skipped here."""
    ours = build_basket(ASOF, [expiry], [term], deal_strikes=[strike])[0]
    vol = 0.009
    if strike is not None and abs(strike - _atm(ours)) > 3.0 * vol * np.sqrt(ours.expiry_time):
        pytest.skip("strike beyond ORE's fallback band")
    ore = _ore_helper(ORE.Period(expiry), ORE.Period(term), vol, strike)
    value = float(market_price(ours, _curve(DISC_RATES), _curve(INDEX_RATES), vol))
    assert value == pytest.approx(ore.marketValue(), rel=1e-13)


def _atm(instrument):
    return float(_legs(instrument, _curve(DISC_RATES), _curve(INDEX_RATES)).forward)


def test_date_helper_market_value_equals_quantlib():
    expiry, end = ORE.Date(3, 8, 2028), ORE.Date(5, 8, 2033)
    ours = build_basket(ASOF, [expiry], [end])[0]
    ore = _ore_helper(expiry, end, 0.0091)
    assert float(market_price(ours, _curve(DISC_RATES), _curve(INDEX_RATES), 0.0091)) == pytest.approx(
        ore.marketValue(), rel=1e-13)


#: `(expiry, term, index tenor in months)`. The 30M swap on the 3M index has ten floating coupons, of
#: which ORE's loop maps nine onto its three fixed ones.
HELPERS = [("1Y", "9Y", 6), ("5Y", "30Y", 3), ("6M", "18M", 6), ("1Y", "30M", 3), ("2Y", "8Y", 12), ("3M", "1Y", 1)]


def _helper(expiry, term, months, strike, dtype=jnp.float64):
    """The helper `strike` away from the money, with its curves, in `dtype`."""
    basket = lambda k: build_basket(ASOF, [expiry], [term], SwapIndexConventions(index_tenor_months=months),  # noqa: E731
                                    deal_strikes=[k])[0]
    ours = basket(None if strike is None else _atm(basket(None)) + strike)
    curves = [ZeroCurve.from_config(ZeroCurveConfig(PILLARS, r), dtype=dtype) for r in (DISC_RATES, INDEX_RATES)]
    return ours.astype(dtype), curves


def _ore_sum(instrument, curves, vol, zeta):
    """`AnalyticLgmSwaptionEngine::calculate`'s sum, its y* by SciPy's Brent to rounding."""
    legs = _legs(instrument, *curves)
    S, S_m1 = (np.asarray(x) for x in _corrections(instrument, legs)[:2])
    forward, D, d0 = float(legs.forward), np.asarray(legs.fixed_df), float(legs.d0)
    strike = forward if instrument.deal_strike is None else float(instrument.deal_strike)
    assert abs(strike - forward) <= 3.0 * vol * np.sqrt(instrument.expiry_time)
    w = 1.0 if strike <= forward else -1.0
    dH = np.asarray(H(REVERSION, instrument.fixed_pay)) - float(H(REVERSION, instrument.float_start[0]))
    amounts = (instrument.fixed_accrual * strike - S) * D
    amounts[-1] += D[-1]
    start = d0 * (1.0 + float(S_m1))
    y = brentq(lambda y: np.sum(amounts * np.exp(-dH * y - 0.5 * dH ** 2 * zeta)) - start, -1.0, 1.0, xtol=1e-16,
               rtol=1e-15)
    return w * (np.sum(amounts * norm.cdf(w * (y + dH * zeta) / np.sqrt(zeta))) - start * norm.cdf(w * y / np.sqrt(zeta)))


@pytest.mark.parametrize("strike", [None, -0.004, 0.004], ids=["atm", "receiver-otm", "payer-otm"])
@pytest.mark.parametrize("expiry, term, months", HELPERS)
def test_the_model_value_is_ores_sum(expiry, term, months, strike):
    """To the rounding of ORE's own form, terms of the notional's size (1) that cancel."""
    helper, curves = _helper(expiry, term, months, strike)
    zeta = 0.009 ** 2 * helper.expiry_time
    model = float(price_pair(helper, *curves, 0.009, REVERSION, zeta)[1])
    assert model == pytest.approx(_ore_sum(helper, curves, 0.009, zeta), abs=1e-14)


@pytest.mark.parametrize("expiry, term, months", HELPERS)
def test_a_swaption_helper_s_floating_leg_telescopes(expiry, term, months):
    """What the engine's form of the sum relies on (`_analytic_lgm`): every floating coupon is paid
    when it ends, where the next begins, and the last when the last fixed coupon is."""
    helper, _ = _helper(expiry, term, months, None)
    np.testing.assert_array_equal(helper.float_pay, helper.float_end)
    np.testing.assert_array_equal(helper.float_start[1:], helper.float_end[:-1])
    assert helper.float_pay[-1] == helper.fixed_pay[-1]


@pytest.mark.parametrize("expiry, term, strike", [("6M", "2Y", -0.018), ("1W", "1Y", 0.002), ("1M", "1Y", 0.006)])
def test_a_cheap_helper_keeps_its_digits_in_float32(expiry, term, strike):
    """Helpers worth 1e-6 to 1e-4 of the notional, over 64 model volatilities: the float32 model
    value within 1e-4 of float64's, ORE's acceptance. ORE's own form leaves the rounding of 1
    (6e-8), up to 0.1% of such a price, and refused calibrations that had converged (106
    of 500 market-risk scenarios of one American)."""
    vol = 0.009
    exact, rounded = (_helper(expiry, term, 6, strike, dtype) for dtype in (jnp.float64, jnp.float32))
    zeta = jnp.linspace(0.9 * vol, 1.1 * vol, 64) ** 2 * exact[0].expiry_time
    reference = np.asarray(price_pair(exact[0], *exact[1], vol, REVERSION, zeta)[1])
    assert 1e-7 < reference.min() and reference.max() < 2e-4
    model = price_pair(rounded[0], *rounded[1], jnp.float32(vol), jnp.float32(REVERSION), zeta.astype(jnp.float32))[1]
    assert model.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(model), reference, rtol=1e-4)


def test_the_bootstrap_reprices_every_helper():
    basket = build_basket(ASOF, ["1Y", "2Y", "3Y", "5Y"], ["9Y", "8Y", "7Y", "5Y"])
    result = bootstrap_sigma(basket, _curve(DISC_RATES), _curve(INDEX_RATES), basket_vols(basket, VOLS, ASOF),
                             REVERSION)
    np.testing.assert_allclose(np.asarray(result.model), np.asarray(result.market), rtol=1e-12)
    assert not np.any(np.asarray(result.hit_ceiling))
    np.testing.assert_allclose(result.times, [b.expiry_time for b in basket][:-1])


def _bermudan(fixed_rate):
    booked = BermudanSwaptionConfig(
        notional=1e6, fixed_rate=fixed_rate, payer=True, exercise_dates=[ASOF + 400], swap_tenor="6Y",
        evaluation_date=ASOF, trade_id="bermudan")
    return dataclasses.replace(booked, exercise_dates=exercisable_dates(booked)[1:])


CALIBRATIONS = [("CoterminalATM", 0.03), ("CoterminalDealStrike", 0.03), ("CoterminalDealStrike", 0.09)]


def _declared():
    """The matrix cells of the cases: the configuration of ORE's engine they give it."""
    return [cell for strategy, fixed_rate in CALIBRATIONS for horizon in (0.0, 0.5)
            for cell in cells("npv", [_bermudan(fixed_rate)], PricingConfig(bermudan=LgmSwaptionEngineConfig(
                reversion=REVERSION, strategy=strategy, shift_horizon=horizon, n_per_std=48, std_devs=6.0,
                bootstrap_tolerance=1e-8)))]


@pytest.mark.ore_parity(_declared(), tolerance="1e-9 relative")
@pytest.mark.parametrize("shift_horizon", [0.0, 0.5], ids=["unshifted", "shift-0.5"])
@pytest.mark.parametrize("strategy, fixed_rate", CALIBRATIONS, ids=["atm", "deal-strike", "deal-strike-beyond-3-std-devs"])
def test_calibrated_bermudan_equals_ores_bootstrap(strategy, fixed_rate, shift_horizon):
    """I-47: the basket is built from the trade's own exercise dates and maturity, struck ATM
    or at the deal strike, and calibrated per trade, as ORE does. ORE calibrates the shifted
    model (its `LgmBuilder` shifts before calibrating), the engine the unshifted one: the
    analytic swaption price reads H only in differences, so both find one volatility (I-32)."""
    cfg = _bermudan(fixed_rate)
    n = len(cfg.exercise_dates)
    strikes = [fixed_rate] * n if strategy == "CoterminalDealStrike" else None
    basket = build_basket(ASOF, list(cfg.exercise_dates), [cfg.maturity_date] * n, deal_strikes=strikes)
    result = bootstrap_sigma(basket, _curve(DISC_RATES), _curve(INDEX_RATES), basket_vols(basket, VOLS, ASOF),
                             REVERSION)
    ore = ore_lgm_swaption_npv(
        evaluation_date=ASOF, curve_times=PILLARS, curve_rates=DISC_RATES, swap=underlying_swap(cfg),
        notional=cfg.notional, fixed_rate=fixed_rate, payer=True, floating_spread=0.0, index_tenor_months=6,
        style="Bermudan", exercise_dates=cfg.exercise_dates, hw_a=REVERSION, hw_sigma=0.01, n_per_std=48,
        std_devs=6.0, index_curve_rates=INDEX_RATES, swaption_vols=VOLS,
        calibration=OreCalibration("Bootstrap", strategy, 1e-8), shift_horizon=shift_horizon).npv
    # Measured worst case 2.1e-11 (ORE's LM optimiser and the engine's bisection find the same
    # root to ~1e-14 in price).
    engine = grid_npv(cfg, a=REVERSION, sigma=Sigma(jnp.asarray(result.times), result.values),
                      curve=ZeroCurveConfig(PILLARS, DISC_RATES), index_curve=ZeroCurveConfig(PILLARS, INDEX_RATES),
                      n_per_std=48, std_devs=6.0, shift_horizon=shift_horizon)
    assert engine == pytest.approx(ore, rel=1e-9)


def test_batched_curves_calibrate_as_one_at_a_time():
    """Per-path recalibration: a batch of path curves gives each path's own calibration."""
    basket = build_basket(ASOF, ["1Y", "2Y", "5Y"], ["9Y", "8Y", "5Y"])
    tenors = jnp.asarray([0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
    shifts = jnp.asarray([-0.004, 0.0, 0.006])
    base_disc, base_idx = _curve(DISC_RATES), _curve(INDEX_RATES)
    ln = lambda curve: log_discount(curve, tenors)  # noqa: E731
    disc = DiscountCurve(tenors, ln(base_disc)[None, :] - shifts[:, None] * tenors[None, :])
    idx = DiscountCurve(tenors, ln(base_idx)[None, :] - shifts[:, None] * tenors[None, :])
    vols = jnp.asarray([[0.008, 0.009, 0.0085], [0.009, 0.0095, 0.009], [0.0075, 0.008, 0.0082]])
    batched = bootstrap_sigma(basket, disc, idx, vols, REVERSION)
    for s in range(3):
        one = bootstrap_sigma(basket, DiscountCurve(tenors, disc.log_discounts[s]),
                              DiscountCurve(tenors, idx.log_discounts[s]), vols[s], REVERSION)
        np.testing.assert_allclose(np.asarray(batched.values[s]), np.asarray(one.values), rtol=1e-14)
    np.testing.assert_allclose(np.asarray(batched.model), np.asarray(batched.market), rtol=1e-12)


def test_swap_index_conventions_shape_the_helpers():
    annual = build_basket(ASOF, ["2Y"], ["5Y"])[0]
    semi = build_basket(ASOF, ["2Y"], ["5Y"], SwapIndexConventions(fixed_tenor="6M"))[0]
    assert annual.fixed_pay.size == 5 and semi.fixed_pay.size == 10
    assert annual.float_pay.size == semi.float_pay.size == 10


def test_the_basket_does_not_depend_on_ores_global_evaluation_date():
    """`build_basket` builds its helpers on their reference date whatever ORE's global
    evaluation date is (another caller's, or the wall clock's), and leaves it as it found it.
    A later global date once made the helper ask for fixings it could not have."""
    settings = ORE.Settings.instance()
    previous = settings.evaluationDate
    try:
        settings.evaluationDate = ASOF
        expected = build_basket(ASOF, ["1Y", "2Y", "5Y"], ["9Y", "8Y", "5Y"])
        later = ORE.Date(1, 1, 2035)
        settings.evaluationDate = later
        basket = build_basket(ASOF, ["1Y", "2Y", "5Y"], ["9Y", "8Y", "5Y"])
        assert settings.evaluationDate == later
    finally:
        settings.evaluationDate = previous
    for ours, theirs in zip(basket, expected):
        for f in dataclasses.fields(ours):
            np.testing.assert_array_equal(np.asarray(getattr(ours, f.name)), np.asarray(getattr(theirs, f.name)))
