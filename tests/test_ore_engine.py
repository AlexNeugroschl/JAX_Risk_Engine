"""
ORE as an engine (decision A-30, `engine.ore.run`): a run request with `engine: "ore"` is computed
by ORE in a child process of the engine worker, in the engine's result format.

  * what ORE cannot run is refused by name at submission (a 400, no run): the engine's own
    analytics, another precision, a second PFE quantile or replicate, exercise decisions, a
    trade past the curves for market risk; the engine's own run refuses a request for ORE;
  * over HTTP, ORE's values are the in-process ORE runs' (`engine.ore.npv`, `engine.ore.market_risk`,
    `engine.ore.exposure`), its cube in the engine's units, its result naming ORE and fingerprinting
    its inputs (`ore_inputs_sha256`, which `inputs_sha256` gives without running ORE);
  * ORE's market risk is the engine's on the same scenarios, to the parity tolerance, an empty
    tail's expected shortfall NaN in both (ORE raises there);
  * a cancel stops ORE's child at once;
  * ORE's inputs are data (`engine.ore.inputs.OreInputs`): a run-time setting is refused, the
    fingerprint moves with an input, a file's contents included, and not with the threads.
"""
import time

import numpy as np
import ORE
import pytest

from engine.api.artifacts import read_array
from engine.ore import run as ore
from engine.ore.exposure import NETTING_SET_PROFILE, ore_xva_run
from engine.ore.inputs import OreInputs
from engine.ore.market_risk import business_days_before, historical_reports, pnl_rows
from engine.ore.npv import ore_npv_run
from engine.run import run
from tests.support import portfolio as shared
from tests.support.runs import models, poll, request_of, run_body, run_over_http, simulation, submit
from tests.test_api_market_risk import HISTORICAL, MONTE_CARLO

TRADES = ("swap-payer", "european-payer", "bond")


def _market_risk(scenarios=HISTORICAL, trades=TRADES, **body):
    named = [shared.trades_json()[n] for n in trades]
    return {**run_body(["market_risk"], named, market_risk={"scenarios": scenarios, "quantiles": [0.99, 0.975]}),
            "engine": "ore", **body}


def _exposure(trades=("swap-payer", "bermudan-payer-physical"), outputs=None, **config):
    body = run_body(["npv", "exposure"], list(trades), outputs=outputs, simulation=simulation(samples=32),
                    models=models(), exposure={"pfe_quantiles": [0.95]}, **config)
    return {**body, "engine": "ore"}


# --- refusals -----------------------------------------------------------------------------------

@pytest.mark.parametrize("change, message", [
    (lambda b: b.update(analytics=["npv", "exposure", "sensitivities"]), "the engine's alone"),
    (lambda b: b["config"].update(precision={"profile": "float32"}), "float64 alone"),
    (lambda b: b["config"].update(execution={"backend": "gpu"}), "float64 alone"),
    (lambda b: b["config"]["exposure"].update(pfe_quantiles=[0.95, 0.99]), "one quantile"),
    (lambda b: b["config"]["simulation"].update(replicates=2), "replicates"),
    (lambda b: b.update(outputs={"exercised": "artifact"}), "exercise decisions"),
], ids=["sensitivities", "precision", "gpu", "two-quantiles", "replicates", "exercised"])
def test_what_ore_cannot_run_is_a_400_and_no_run(test_client, change, message):
    body = _exposure()
    change(body)
    response = test_client.post("/runs", json=body)
    assert response.status_code == 400 and message in response.json()["detail"], response.text


def test_the_engines_run_refuses_a_request_for_ore():
    with pytest.raises(ValueError, match="engine.ore.run"):
        run(request_of(_exposure()))


def test_an_unknown_engine_is_a_422(test_client):
    assert test_client.post("/runs", json={**_exposure(), "engine": "quantlib"}).status_code == 422


# --- ORE's values over HTTP ---------------------------------------------------------------------

@pytest.mark.slow
def test_npv_and_exposure_are_ores_with_its_cube_in_the_engines_units(test_client):
    body = _exposure(outputs={"npv_cube": "inline"})
    result = run_over_http(test_client, body)
    request = request_of(body)
    npv = ore_npv_run(request.market, request.portfolio, request.config.pricing)
    xva = ore_xva_run(request.market, request.portfolio, request.config.cam(), request.config.pricing, 0.95)
    assert result["engine"]["name"] == "ore" and result["exposure"]["precision"] is None
    assert [t["npv"] for t in result["trades"]] == [npv.npv[t.trade_id] for t in request.portfolio]
    assert result["npv"] == pytest.approx(sum(npv.npv.values()), rel=1e-15)
    netting = result["exposure"]["netting_set"]
    np.testing.assert_array_equal(netting["epe"], xva.exposure[NETTING_SET_PROFILE]["EPE"])
    np.testing.assert_array_equal(netting["pfe"]["PFE_95"], xva.exposure[NETTING_SET_PROFILE]["PFE"])
    for row, trade in zip(result["trades"], request.portfolio):
        np.testing.assert_array_equal(row["exposure"]["ene"], xva.exposure[trade.trade_id]["ENE"])
    cube = np.asarray(result["exposure"]["npv_cube"]["values"])
    np.testing.assert_allclose(cube, xva.cube * xva.numeraire[:, :, None], rtol=1e-15, atol=0.0)
    assert result["ore_inputs_sha256"] == ore.inputs_sha256(request)


@pytest.mark.slow
@pytest.mark.parametrize("scenarios", [HISTORICAL, MONTE_CARLO], ids=["historical", "monte-carlo"])
def test_market_risk_is_ores_and_the_engines_on_the_same_scenarios(test_client, scenarios):
    body = _market_risk(scenarios)
    result = run_over_http(test_client, body)
    risk = result["market_risk"]
    pnl = read_array(risk["pnl"], lambda url: test_client.get(url).content)
    request = request_of(body)
    drawn, batches = ore._batches(request)
    reports = historical_reports(*batches[0].arguments, include_npv=True)
    rows = {(d1, d2, trade): value for d1, d2, trade, value in pnl_rows(reports["historical_PnL"])}
    dates, horizon = batches[0].arguments[4], batches[0].arguments[5]
    expected = [[rows[(dates[i], dates[i + horizon], t)] for t in TRADES] for i in range(batches[0].scenarios)]
    np.testing.assert_array_equal(pnl, np.asarray(expected))
    assert risk["num_scenarios"] == drawn.shifts.shape[0] and risk["source"] == scenarios["source"]
    statistics = ORE.RiskStatistics()
    statistics.add(ORE.DoubleVector(pnl.sum(axis=1).tolist()))
    assert risk["risk"]["VaR_99"] == statistics.valueAtRisk(0.99)
    shortfall = ore._expected_shortfall(statistics, 0.975)  # NaN where the tail is empty, as the engine's
    assert risk["risk"]["ES_97.5"] == (None if np.isnan(shortfall) else shortfall)
    engine = run(request_of({**body, "engine": "jax"})).market_risk
    scale = np.max(np.abs(np.asarray(engine.pnl)))
    np.testing.assert_allclose(pnl, np.asarray(engine.pnl), rtol=0.0, atol=1e-8 * scale)


def test_a_history_of_the_scenarios_moves_by_each_shift():
    request = request_of(_market_risk(MONTE_CARLO))
    drawn, batches = ore._batches(request)
    history, horizon = batches[0].arguments[3], drawn.horizon_days
    np.testing.assert_allclose(history[horizon:] - history[:-horizon], drawn.shifts, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(history[0], drawn.factors.base_rates())
    assert batches[0].arguments[4] == business_days_before(request.market.asof, len(history))


@pytest.mark.slow
def test_a_cancel_stops_ores_child_at_once(test_client):
    body = _market_risk({**MONTE_CARLO, "num_scenarios": 4000}, trades=("bermudan-payer-physical",) * 1)
    run_id = submit(test_client, body)
    deadline = time.monotonic() + 120
    while test_client.get(f"/runs/{run_id}").json()["status"] == "pending" and time.monotonic() < deadline:
        time.sleep(0.2)
    time.sleep(2.0)  # ORE's child is running
    started = time.monotonic()
    assert test_client.post(f"/runs/{run_id}/cancel").status_code == 200
    status = poll(test_client, run_id, timeout_s=60)
    assert status["status"] == "cancelled" and "'ore'" in status["error"]
    assert time.monotonic() - started < 15.0


# --- ORE's inputs as data -----------------------------------------------------------------------

def test_a_run_time_setting_or_an_unknown_one_is_not_an_input():
    inputs = OreInputs(shared.ASOF)
    for name in ("setThreads", "setResultsPath", "setNoSuchThing", "run"):
        with pytest.raises(AttributeError):
            getattr(inputs, name)
    with pytest.raises(TypeError, match="fingerprint"):
        inputs.setPortfolio(object())


def test_the_fingerprint_moves_with_every_input_and_reads_files_by_their_contents():
    def built(portfolio="<Portfolio/>", text="a,b\n"):
        inputs = OreInputs(shared.ASOF, ["20260730 ZERO/RATE/USD/X/A365/2027-07-30 0.03"])
        inputs.setPortfolio(portfolio)
        inputs.setThetaPeriod(ORE.Period(1, ORE.Days))
        inputs.setScenarioReader(inputs.file("scenarios.csv", text))
        return inputs.sha256()

    assert built() == built()
    assert len({built(), built(portfolio="<Portfolio></Portfolio>"), built(text="a,c\n")}) == 3


def test_the_fingerprint_is_the_same_on_any_backend_and_moves_with_a_trade():
    body = _market_risk()
    base = ore.inputs_sha256(request_of(body))
    on_cpu = {**body, "config": {**body["config"], "execution": {"backend": "cpu"}}}
    assert ore.inputs_sha256(request_of(on_cpu)) == base
    body["portfolio"][0] = {**body["portfolio"][0], "notional": 2e7}
    assert ore.inputs_sha256(request_of(body)) != base
