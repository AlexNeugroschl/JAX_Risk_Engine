"""
The comparison call (decision A-31, `engine.api.comparisons`, `engine.api.compare`).

  * readings: two runs' figures by name; exact within `atol + rtol * scale`; NaN in both agrees, in
    one fails; a figure drawn from each engine's own paths read in standard errors (the engine's
    times sqrt 2 when ORE gives none), unjudged without any; the P&L attribution test;
  * hosts: `JAX_RISK_BACKENDS` parsed, refused by name when malformed;
  * refusals before any run: no oracle, an unknown one, a variant its engine refuses, an earlier
    run that is missing, of another request, or stale (ORE's inputs, or the engine, changed);
  * over HTTP: the engine at float64 and float32 and ORE as variants, each an ordinary run,
    compared against two oracles, timed, the speedups shown; exposure against ORE read by
    sampling error; a run of another host imported with its artifacts; an earlier run of ORE's
    as the oracle; a cancel completing the comparison with what it has, and a retry rerunning it.
"""
import copy
import json
import math

import numpy as np
import pytest

from engine.api import routes
from engine.api.compare import EXACT, SAMPLING, UNJUDGED, Figure, Tolerance, attribution, compare, figures
from engine.api.comparisons import (
    ComparisonRequestSchema, Comparisons, LocalHost, RemoteHost, backend_hosts, variant_body, VariantSchema,
)
from tests.support.runs import models, run_body, simulation
from tests.test_api_market_risk import HISTORICAL

FLOAT32 = {"profile": "float32"}


def _market_risk_request(trades=("swap-payer", "european-payer")):
    from tests.support import portfolio as shared
    named = [shared.trades_json()[n] for n in trades]
    return run_body(["npv", "market_risk"], named, outputs={"pnl": "artifact"},
                    market_risk={"scenarios": HISTORICAL, "quantiles": [0.9]})


def _exposure_request():
    return run_body(["npv", "exposure"], ["swap-payer", "european-payer"], outputs={"npv_cube": "artifact"},
                    simulation=simulation(samples=64), models=models(), exposure={"pfe_quantiles": [0.95]})


def _wait(client, comparison_id, timeout=900):
    import time
    deadline = time.monotonic() + timeout
    while True:
        status = client.get(f"/comparisons/{comparison_id}", params={"wait": 30}).json()
        if status["status"] == "done" or time.monotonic() > deadline:
            return status


# --- readings -----------------------------------------------------------------------------------

def test_a_results_figures_by_name():
    document = {"npv": 3.0, "trades": [{"trade_id": "a", "npv": 1.0, "exposure": {
        "times": [0.0, 1.0], "epe": [1.0, 2.0], "ene": [0.0, 0.5], "ee_b": [1.0, 2.1], "eee_b": [1.0, 2.1],
        "pfe": {"PFE_95": [1.0, 3.0]}, "epe_standard_error": [0.0, 0.1], "ene_standard_error": [0.0, 0.05]}}],
        "market_risk": {"risk": {"VaR_99": 5.0, "ES_99": None, "ES_99_tailCount": 3.0}, "base_npv": 3.0,
                        "trades": [{"trade_id": "a", "base_npv": 3.0}],
                        "pnl": {"form": "inline", "values": [[1.0], [-2.0]]}}}
    out = figures(document)
    assert set(out) == {"npv", "trades/a/npv", "exposure/trades/a/epe", "exposure/trades/a/ene",
                        "exposure/trades/a/ee_b", "exposure/trades/a/eee_b", "exposure/trades/a/PFE_95",
                        "market_risk/VaR_99", "market_risk/ES_99", "market_risk/base_npv",
                        "market_risk/trades/a/base_npv", "market_risk/pnl", "market_risk/portfolio_pnl"}
    assert math.isnan(out["market_risk/ES_99"].values) and out["exposure/trades/a/epe"].drawn
    np.testing.assert_array_equal(out["exposure/trades/a/epe"].standard_error, [0.0, 0.1])
    assert out["exposure/trades/a/PFE_95"].standard_error is None and not out["npv"].drawn


def test_an_exact_reading_within_and_outside_tolerance_and_nan():
    oracle = {"x": Figure(np.array([100.0, 200.0])), "n": Figure(np.array([math.nan])), "m": Figure(np.array([1.0]))}
    close = {"x": Figure(np.array([100.0, 200.01])), "n": Figure(np.array([math.nan])), "m": Figure(np.array([math.nan]))}
    result = compare(close, oracle, same_paths=True, tolerance=Tolerance(rtol=1e-4, atol=0.0))
    assert result["x"].reading == EXACT and result["x"].passes and result["x"].relative_error == pytest.approx(5e-5)
    assert result["n"].passes and result["m"].passes is False and result["m"].note == "NaN in one run only"
    far = compare({"x": Figure(np.array([100.0, 201.0]))}, oracle, same_paths=True)
    assert far["x"].passes is False


def test_a_figure_drawn_from_each_engines_paths_is_read_in_standard_errors():
    oracle = Figure(np.array([0.0, 10.0]), drawn=True)                       # ORE: no standard error
    near = Figure(np.array([0.0, 10.5]), drawn=True, standard_error=np.array([0.0, 0.25]))
    far = Figure(np.array([0.0, 12.0]), drawn=True, standard_error=np.array([0.0, 0.25]))
    read = lambda c, o: compare({"f": c}, {"f": o}, same_paths=False)["f"]  # noqa: E731
    assert read(near, oracle).reading == SAMPLING
    assert read(near, oracle).sigmas == pytest.approx(0.5 / (0.25 * math.sqrt(2)))
    assert read(near, oracle).passes and read(far, oracle).passes is False
    both = Figure(np.array([0.0, 10.0]), drawn=True, standard_error=np.array([0.0, 0.25]))
    assert read(near, both).sigmas == pytest.approx(0.5 / (0.25 * math.sqrt(2)))
    unjudged = read(Figure(np.array([0.0, 10.5]), drawn=True), oracle)
    assert unjudged.reading == SAMPLING and unjudged.passes is None and "standard error" in unjudged.note
    assert compare({"f": near}, {"f": oracle}, same_paths=True)["f"].reading == EXACT
    assert compare({"f": Figure(np.zeros(3))}, {"f": Figure(np.zeros(2))}, same_paths=True)["f"].reading == UNJUDGED


def test_the_pnl_attribution_test():
    pnl = np.random.default_rng(1).normal(size=500)
    same = {"market_risk/portfolio_pnl": Figure(pnl)}
    green = attribution({"market_risk/portfolio_pnl": Figure(pnl * 1.0001)}, same)
    assert green["green"] and green["spearman"] > 0.99 and green["kolmogorov_smirnov"] < 0.01
    red = attribution({"market_risk/portfolio_pnl": Figure(np.random.default_rng(2).normal(size=500))}, same)
    assert not red["green"] and attribution({}, same) is None


def test_the_hosts_of_each_backend():
    assert backend_hosts({}) == {}
    assert backend_hosts({"JAX_RISK_BACKENDS": '{"gpu": "http://10.0.0.5:8000/"}'}) == {"gpu": "http://10.0.0.5:8000"}
    for text in ('{"fpga": "http://x"}', '{"gpu": "ftp://x"}', "[1]", "not json"):
        with pytest.raises(ValueError, match="JAX_RISK_BACKENDS"):
            backend_hosts({"JAX_RISK_BACKENDS": text})


def test_a_variant_changes_only_engine_backend_and_precision():
    request = {**_market_risk_request(), "idempotency_key": "k"}
    body = variant_body(request, VariantSchema(backend="gpu", precision=FLOAT32), keep=True)
    assert body["config"]["execution"]["backend"] == "gpu" and body["config"]["precision"]["profile"] == "float32"
    assert "execution" not in body["config"]["precision"]  # one execution policy, in config.execution
    allowed = variant_body(request, VariantSchema(precision={"execution": {"mode": "allow_emulation"}}), False)
    assert allowed["config"]["execution"]["mode"] == "allow_emulation"
    assert "idempotency_key" not in body and body["keep"] and body["engine"] == "jax"
    assert variant_body(request, VariantSchema(engine="ore"), False)["config"]["execution"] == {"backend": "cpu"}
    stripped = {k: v for k, v in body.items() if k not in ("engine", "keep")}
    stripped["config"] = {k: v for k, v in body["config"].items() if k not in ("precision", "execution")}
    original = copy.deepcopy(request)
    original.pop("idempotency_key")
    assert stripped == original


# --- refusals -----------------------------------------------------------------------------------

@pytest.mark.parametrize("change, message", [
    (lambda b: b.update(variants={"f32": {"precision": FLOAT32}}), "no variant is the engine at the default"),
    (lambda b: b.update(oracles=["nope"]), "'nope' is not a variant"),
    (lambda b: b["variants"].update(ore={"engine": "ore", "precision": FLOAT32}), "variants.ore: config.precision"),
    (lambda b: b.update(oracles=[{"name": "old", "run_id": "missing"}]), "is not in this queue"),
], ids=["no-oracle", "unknown-oracle", "ore-precision", "missing-earlier-run"])
def test_what_a_comparison_cannot_run_is_a_400_and_no_run(test_client, change, message):
    body = {"request": _market_risk_request(), "variants": {"f64": {}, "f32": {"precision": FLOAT32}}}
    change(body)
    before = len(routes.job_queue()._execute("SELECT id FROM jobs"))
    response = test_client.post("/comparisons", json=body)
    assert response.status_code == 400 and message in response.json()["detail"], response.text
    assert len(routes.job_queue()._execute("SELECT id FROM jobs")) == before


# --- over HTTP ----------------------------------------------------------------------------------

@pytest.mark.slow
def test_the_engine_and_ore_compared_against_two_oracles(test_client):
    body = {"request": _market_risk_request(), "repeats": 1, "oracles": ["f64", "ore"],
            "variants": {"f64": {}, "f32": {"precision": FLOAT32}, "ore": {"engine": "ore"}}}
    response = test_client.post("/comparisons", json=body)
    assert response.status_code == 202, response.text
    status = _wait(test_client, response.json()["comparison_id"])
    assert status["status"] == "done" and len(status["runs"]) == 6
    assert all(run["status"] == "done" for run in status["runs"])
    document = status["result"]
    pairs = {(a["candidate"], a["oracle"]): a for a in document["accuracy"]}
    assert set(pairs) == {("f32", "f64"), ("ore", "f64"), ("f64", "ore"), ("f32", "ore")}
    ore = pairs[("f64", "ore")]
    assert ore["passes"] and not ore["same_paths"] and ore["attribution"]["green"]
    assert ore["figures"]["market_risk/pnl"]["reading"] == "exact"
    assert pairs[("f32", "f64")]["passes"] and 0.0 < pairs[("f32", "f64")]["worst_relative_error"] < 1e-4
    for name in ("f64", "f32", "ore"):
        timing = document["variants"][name]["timing"]
        assert timing["first_seconds"] > 0 and timing["warm_runs"] == 1 and timing["seconds"] > 0
    assert document["variants"]["ore"]["engine_identity"]["name"] == "ore"
    assert document["variants"]["f32"]["products"]
    assert {(s["candidate"], s["oracle"]) for s in document["speedups"]} == set(pairs)
    for run in status["runs"]:
        assert test_client.get(f"/runs/{run['local_id']}").json()["status"] == "done"


@pytest.mark.slow
def test_exposure_against_ore_is_read_by_sampling_error(test_client):
    body = {"request": _exposure_request(), "oracles": ["ore"], "variants": {"f64": {}, "ore": {"engine": "ore"}}}
    status = _wait(test_client, test_client.post("/comparisons", json=body).json()["comparison_id"])
    accuracy = status["result"]["accuracy"][0]
    figures_ = accuracy["figures"]
    assert figures_["exposure/netting_set/epe"]["reading"] == "sampling"
    assert figures_["exposure/netting_set/epe"]["sigmas"] < 4.0 and figures_["exposure/netting_set/epe"]["passes"]
    assert figures_["exposure/netting_set/PFE_95"]["passes"] is None   # no standard error for a quantile
    assert figures_["npv"]["reading"] == "exact" and figures_["npv"]["passes"]
    assert figures_["exposure/npv_cube"]["reading"] == "sampling" and figures_["exposure/npv_cube"]["passes"] is None


@pytest.mark.slow
def test_a_run_of_another_host_is_imported_with_its_artifacts(test_client):
    remote = RemoteHost("http://remote", client=test_client)
    queue = routes.job_queue()
    local = LocalHost(queue, routes._ensure_worker, lambda: None)
    comparisons = Comparisons(local, {"cpu": "http://remote"}, remote=lambda url: remote)
    raw = {"request": _market_risk_request(), "variants": {"here": {}, "there": {"backend": "cpu"}}}
    schema = ComparisonRequestSchema.model_validate(raw)
    comparison_id = comparisons.submit(schema, json.dumps(raw).encode())
    from engine.api.comparisons import wait
    row = wait(lambda: comparisons.advance(comparison_id), 600)
    runs = {run["variant"]: run for run in json.loads(row.runs)}
    there = runs["there"]
    assert there["host"] == "http://remote" and there["local_id"] != there["run_id"]
    imported = queue.get(there["local_id"])
    assert imported.origin == f"http://remote/runs/{there['run_id']}" and imported.started is not None
    document = json.loads(row.result)
    assert document["accuracy"][0]["candidate"] == "there" and document["accuracy"][0]["passes"]
    pnl = json.loads(imported.result)["market_risk"]["pnl"]
    assert all(f"/runs/{imported.id}/" in chunk["url"] for chunk in pnl["chunks"])


@pytest.mark.slow
def test_an_earlier_run_of_ore_is_an_oracle_until_it_is_stale(test_client):
    request = _market_risk_request()
    first = _wait(test_client, test_client.post("/comparisons", json={
        "request": request, "variants": {"ore": {"engine": "ore"}}, "oracles": ["ore"]}).json()["comparison_id"])
    ore_run = first["runs"][0]["local_id"]
    earlier = {"name": "ore-before", "run_id": ore_run}
    body = {"request": request, "variants": {"f64": {}}, "oracles": [earlier]}
    status = _wait(test_client, test_client.post("/comparisons", json=body).json()["comparison_id"])
    accuracy = status["result"]["accuracy"][0]
    assert (accuracy["candidate"], accuracy["oracle"], accuracy["passes"]) == ("f64", "ore-before", True)
    assert status["result"]["variants"]["ore-before"]["earlier_run"] == ore_run

    other = copy.deepcopy(request)
    other["portfolio"][0]["notional"] = 2e7
    response = test_client.post("/comparisons", json={**body, "request": other})
    assert response.status_code == 400 and "of another request" in response.json()["detail"]

    queue = routes.job_queue()
    job = queue.get(ore_run)
    stale = json.loads(job.result)
    stale["ore_inputs_sha256"] = "0" * 64
    copied = queue.import_run(job.request, lambda job_id: json.dumps(stale), origin="test", worker=None,
                              submitted=job.submitted, started=job.started, finished=job.finished)
    response = test_client.post("/comparisons", json={**body, "oracles": [{"name": "old", "run_id": copied}]})
    assert response.status_code == 400 and "stale" in response.json()["detail"]


@pytest.mark.slow
def test_a_cancel_completes_the_comparison_and_a_retry_runs_it_again(test_client):
    body = {"request": _market_risk_request(), "variants": {"f64": {}, "f32": {"precision": FLOAT32}}}
    comparison_id = test_client.post("/comparisons", json=body).json()["comparison_id"]
    cancelled = test_client.post(f"/comparisons/{comparison_id}/cancel").json()
    if cancelled["status"] != "done":
        cancelled = _wait(test_client, comparison_id)
    assert cancelled["status"] == "done"
    assert any(run["status"] == "cancelled" for run in cancelled["runs"]) or cancelled["result"]["accuracy"]
    retried = test_client.post(f"/comparisons/{comparison_id}/retry").json()
    assert retried["status"] in ("running", "done")
    final = _wait(test_client, comparison_id)
    assert final["status"] == "done" and all(run["status"] == "done" for run in final["runs"])
    assert final["result"]["accuracy"][0]["candidate"] == "f32"


def test_an_unknown_comparison_is_a_404(test_client):
    assert test_client.get("/comparisons/nope").status_code == 404
    assert test_client.post("/comparisons/nope/cancel").status_code == 404


def test_the_precision_of_each_comparison_format(test_client):
    from engine.api.requests import PrecisionSchema
    from engine.precision import COMPARISON_FORMATS, Precision, format_precision

    formats = test_client.get("/precision/formats").json()
    assert list(formats) == list(COMPARISON_FORMATS)
    assert PrecisionSchema.model_validate(formats["float64"]).to_dataclass() == Precision()
    bf16 = PrecisionSchema.model_validate(formats["bfloat16"]).to_dataclass()
    assert bf16 == format_precision("bfloat16") and not bf16.names_float64
