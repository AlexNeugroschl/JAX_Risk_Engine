"""API timings must include result retrieval and never duplicate ORE scenario valuation."""
import dataclasses
import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from benchmarks.api_comparison import ORE_PACKAGE, basel, compare, load_points, request_body, timed_request, write_report
from benchmarks.api_worker import ore_result
from engine.api.requests import RunRequestSchema
from tests.support.precision_campaigns import comparison


@pytest.mark.parametrize("single", [True, False])
def test_public_request_keeps_the_existing_workload_and_shocks(single):
    from engine.risk.market import historical_scenarios

    campaign = comparison(single)
    body = request_body(campaign, 128, 7, "float64", "artifact")
    request = RunRequestSchema.model_validate(body).check()
    assert request.portfolio == campaign.trades
    assert request.config.pricing == campaign.pricing
    source = body["config"]["market_risk"]["scenarios"]
    levels = np.asarray(source["history"])
    h = campaign.horizon_days
    np.testing.assert_allclose(levels[h:] - levels[:-h], np.asarray(campaign.scenarios(128, 7).shifts),
                               rtol=0, atol=1e-16)
    assert source["dates"] is None  # ORE assigns dates only within its bounded native batches.
    assert source["source"] == "historical"  # Synthetic input representation, stated in the report.
    assert historical_scenarios(request.config.market_risk.scenarios.factors, levels, h).num_scenarios == 128


def test_ore_executes_once_and_reuses_trade_pnl(monkeypatch):
    campaign = comparison(True)
    body = request_body(campaign, 128, 1, "float64", "inline")
    source = body["config"]["market_risk"]["scenarios"]
    import ORE
    from tests.support.ore_market_risk_oracle import business_days_before
    dates = business_days_before(campaign.market.asof, 128 + source["horizon_days"])
    h = source["horizon_days"]
    pnl = np.arange(-128., 0.)
    calls = []

    def run(*args, **kwargs):
        calls.append((args, kwargs))
        return {"historical_PnL": {"PLDate1": dates[:-h], "PLDate2": dates[h:],
                                  "Portfolio": ["swap"] * 128, "PLAmount": pnl,
                                  "RiskClass": ["All"] * 128, "RiskType": ["All"] * 128},
                "npv": {"TradeId": ["swap"], "NPV": [1000.]}}

    monkeypatch.setattr("tests.support.ore_market_risk_oracle._run", run)
    result = ore_result(RunRequestSchema.model_validate(body)).market_risk
    assert len(calls) == 1
    assert calls[0][0][-1] is True and calls[0][1] == {"include_npv": True, "threads": 1}
    np.testing.assert_array_equal(result.pnl[:, 0], pnl)
    np.testing.assert_array_equal(result.portfolio_pnl, pnl)
    assert result.base_npv == 1000.
    stats = ORE.RiskStatistics()
    stats.add(ORE.DoubleVector(pnl.tolist()))
    assert result.risk["VaR_99"] == stats.valueAtRisk(.99)
    assert result.risk["ES_99"] == stats.expectedShortfall(.99)


def test_ores_threads_do_not_move_its_numbers():
    """ORE's multi-threaded valuation engine splits the trades and returns the same P&L, so the
    baseline may use every core."""
    schema = RunRequestSchema.model_validate(request_body(comparison(), 128, 1, "float64", "inline"))
    one, four = (ore_result(schema, threads=n).market_risk for n in (1, 4))
    np.testing.assert_array_equal(four.pnl, one.pnl)
    assert four.base_npv_per_trade == one.base_npv_per_trade and four.risk == one.risk


def test_ore_does_not_silently_ignore_precision():
    body = request_body(comparison(True), 128, 1, "float32", "inline")
    with pytest.raises(ValueError, match="float64 only"):
        ore_result(RunRequestSchema.model_validate(body))


def test_native_batches_do_not_repeat_or_omit_scenarios(monkeypatch):
    from tests.support.ore_market_risk_oracle import _run

    schema = RunRequestSchema.model_validate(request_body(comparison(True), 128, 1, "float64", "inline"))
    baseline = ore_result(schema).market_risk
    calls = []

    def counted(*args, **kwargs):
        calls.append((np.array(args[3]), kwargs["include_npv"]))
        return _run(*args, **kwargs)

    monkeypatch.setattr("benchmarks.api_worker.ORE_BATCH_SCENARIOS", 64)
    monkeypatch.setattr("tests.support.ore_market_risk_oracle._run", counted)
    batched = ore_result(schema).market_risk
    assert len(calls) == 2 and [base for _, base in calls] == [True, False]
    h = schema.config.market_risk.scenarios.horizon_days
    observed = np.concatenate([levels[h:] - levels[:-h] for levels, _ in calls])
    levels = np.asarray(schema.config.market_risk.scenarios.history)
    np.testing.assert_array_equal(observed, levels[h:] - levels[:-h])
    np.testing.assert_allclose(batched.pnl, baseline.pnl, rtol=1e-12, atol=1e-8)
    assert batched.risk == baseline.risk


def test_clock_includes_submit_polls_and_artifact_fetch(monkeypatch):
    from engine.api.artifacts import array_artifact, items_record

    reference, chunks = array_artifact(np.ones((128, 1)), "pnl", "/runs/job/artifacts/pnl",
                                      ("scenario", "trade"), items_record("trade", ["swap"]))
    reference["form"] = "artifact"
    clock = [0.]
    calls, polls = [], []

    def handle(request):
        calls.append(request.url.path)
        clock[0] += 1.
        if request.method == "POST":
            return httpx.Response(202, json={"run_id": "job"})
        if request.url.path == "/runs/job":
            polls.append(1)
            if len(polls) == 1:
                return httpx.Response(200, json={"status": "running"})
            return httpx.Response(200, json={"status": "done", "result": {"analytics": ["market_risk"],
                                                                       "market_risk": {"pnl": reference}}})
        return httpx.Response(200, content=chunks[int(request.url.path.rsplit("/", 1)[1])])

    monkeypatch.setattr("benchmarks.api_comparison.time.perf_counter", lambda: clock[0])
    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handle)) as client:
        elapsed, run_id, _, pnl = timed_request(client, {}, 30)
    assert elapsed == len(calls) == 3 + len(chunks)
    assert run_id == "job" and pnl.shape == (128, 1)
    assert calls[-1].startswith("/runs/job/artifacts/")


def test_failed_job_is_not_a_successful_timing():
    def handle(request):
        return httpx.Response(202, json={"run_id": "job"}) if request.method == "POST" else \
            httpx.Response(200, json={"status": "failed", "error": "calibration failed"})

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(RuntimeError, match="calibration failed"):
            timed_request(client, {}, 30)


def saved_point(root, implementation="ore", shift=0.):
    from demos.benchmark_reporting import atomic_json

    root.mkdir()
    body = request_body(comparison(True), 128, 1, "float64", "inline")
    atomic_json(root / "requests.json", {"1": body})
    np.savez(root / "sample.npz", **{"inputs/shifts": np.zeros((128, 20)),
                                     "portfolio/PnL": np.arange(128.) + shift})
    samples = [{"seed": 1, "phase": phase, "seconds": 2. if implementation == "ore" else 1.,
                "run_id": f"{implementation}-{phase}", "snapshot": "sample.npz", "compiles": 0}
               for phase in (("repeat",) if implementation == "ore" else ("first", "repeat"))]
    return {"campaign": "comparison_single", "kind": "market_risk", "implementation": implementation, "backend": "cpu",
            "paths": 128,
            "label": "ore:float64" if implementation == "ore" else "float64", "status": "ok", "root": str(root),
            "seeds": [1], "repeats": 1, "output": "inline", "samples": samples,
            "environment": {"environment": {"engine": "same", "tool_digest": "same", "versions": {ORE_PACKAGE: "1.8"}}}}


def test_speedup_requires_matched_outputs_and_complete_fresh_jobs(tmp_path):
    ore = saved_point(tmp_path / "ore")
    jax = saved_point(tmp_path / "jax", "jax")
    report = write_report(tmp_path, [ore, jax], 1e-4, 1e-8)
    assert report["comparisons"][1]["ore_speedup"] == 2.
    jax["samples"][1]["run_id"] = jax["samples"][0]["run_id"]
    report = write_report(tmp_path, [ore, jax], 1e-4, 1e-8)
    assert report["comparisons"][1]["status"] == "failed"
    assert report["comparisons"][1]["ore_speedup"] is None


def test_a_miss_is_shown_beside_its_time_and_speedup(tmp_path):
    ore = saved_point(tmp_path / "ore")
    jax = saved_point(tmp_path / "jax", "jax", shift=1.)
    row = write_report(tmp_path, [ore, jax], 1e-4, 1e-8)["comparisons"][1]
    assert row["accuracy"] == "FAIL" and row["ore_speedup"] == 2. and row["repeat_median_seconds"] == 1.
    assert row["pnl_error"] == pytest.approx(1. / 127.)
    assert row["basel"]["green"] and row["basel"]["passes"] is None   # one seed: no sampling error
    (line,) = [l for l in (tmp_path / "report.md").read_text(encoding="utf-8").splitlines() if "jax / cpu" in l]
    assert "2.0000" in line and "7.87e-03" in line and "FAIL" in line and "green" in line


def test_the_basel_label_follows_a_11(tmp_path):
    """The attribution test at every seed, and the VaR/ES errors against their spread over seeds."""
    rng = np.random.default_rng(0)
    pnl = [rng.standard_normal(400) for _ in range(3)]

    def pairs(change):
        out = []
        for i, x in enumerate(pnl):
            files = tmp_path / f"{i}-ore.npz", tmp_path / f"{i}-run.npz"
            for file, y in zip(files, (x, change(x))):
                np.savez(file, **{"portfolio/PnL": y, "portfolio/VaR_99": np.sort(-y)[-4]})
            out.append(files)
        return out

    exact = basel(pairs(lambda x: x))
    assert exact["passes"] is True and exact["error_share"] == 0. and exact["spearman"] == pytest.approx(1.)
    close = basel(pairs(lambda x: x * 1.05))
    assert close["green"] and close["error_share"] > 0.01 and close["passes"] is False
    noise = basel(pairs(lambda x: rng.standard_normal(400)))
    assert not noise["green"] and noise["passes"] is False
    assert basel(pairs(lambda x: x)[:2])["passes"] is None


def test_an_ore_baseline_is_reused_by_later_engine_versions(tmp_path):
    """ORE's result depends on the request and on ORE; the engine's points come from one version."""
    from demos.benchmark_reporting import atomic_json

    ore, jax = saved_point(tmp_path / "ore"), saved_point(tmp_path / "jax", "jax")
    jax["environment"]["environment"]["engine"] = "later"
    assert write_report(tmp_path, [ore, jax], 1e-4, 1e-8)["comparisons"][1]["accuracy"] == "PASS"
    jax["environment"]["environment"]["versions"][ORE_PACKAGE] = "1.9"
    with pytest.raises(ValueError, match="ORE versions differ"):
        compare(ore, jax, 1e-4, 1e-8)
    other = saved_point(tmp_path / "other", "jax")
    other["label"] = "float32"
    requests = []
    for point in (jax, other):
        request = {k: point[k] for k in ("campaign", "implementation", "backend", "label", "paths")}
        requests.append({**request, "directory": Path(point.pop("root")).name})
        atomic_json(tmp_path / requests[-1]["directory"] / "result.json", {**point, **requests[-1]})
    atomic_json(tmp_path / "manifest.json", {"schema_version": 2, "transport": "api", "requests": requests})
    with pytest.raises(ValueError, match="different source trees"):
        load_points([tmp_path])


def test_financial_settings_and_output_modes_must_match(tmp_path):
    from demos.benchmark_reporting import atomic_json

    ore = saved_point(tmp_path / "ore")
    jax = saved_point(tmp_path / "jax", "jax")
    bodies = json.loads((tmp_path / "jax/requests.json").read_text())
    bodies["1"]["portfolio"][0]["notional"] *= 2
    atomic_json(tmp_path / "jax/requests.json", bodies)
    with pytest.raises(ValueError, match="workloads differ"):
        compare(ore, jax, 1e-4, 1e-8)
    jax["output"] = "artifact"
    with pytest.raises(ValueError, match="output requirements differ"):
        compare(ore, jax, 1e-4, 1e-8)


def _small_exposure():
    """The `american_exposure` workload on three of its Americans and its first three dates."""
    from tests.support.precision_campaigns import american_exposure

    campaign = american_exposure()
    trades = tuple(sorted(campaign.trades, key=lambda t: t.maturity_date)[:3])
    return dataclasses.replace(campaign, trades=trades,
                               simulation=dataclasses.replace(campaign.simulation, dates=campaign.simulation.dates[:3]))


def test_an_exposure_request_is_the_campaigns_simulation():
    """The exposure workload's request: its models, dates, paths and seed, no cube returned."""
    campaign = _small_exposure()
    body = request_body(campaign, 128, 5, "float32", "artifact")
    request = RunRequestSchema.model_validate(body).check()
    assert request.analytics == ("exposure",) and not request.include_npv_cube
    assert request.portfolio == campaign.trades and request.config.pricing == campaign.pricing
    assert request.config.cam() == campaign.scenarios(128, 5)
    assert request.config.precision == next(c.precision for c in campaign.cases if c.label == "float32")


def exposure_point(root, implementation, label, epe):
    """A saved exposure point whose netting set's EPE is `epe` (every other profile 0)."""
    from demos.benchmark_reporting import atomic_json

    point = saved_point(root, implementation)
    body = request_body(_small_exposure(), 128, 1, "float64", "inline")
    atomic_json(root / "requests.json", {"1": body})
    np.savez(root / "sample.npz", **{"inputs/simulation": np.arange(5), "netting_set/EPE": np.asarray(epe, float),
                                     "netting_set/PFE_95": np.ones(3)})
    return {**point, "campaign": "american_exposure", "kind": "exposure", "label": label}


def test_exposure_accuracy_is_read_against_the_engines_float64_run_and_ore_beside_it(tmp_path):
    """Both engines draw their own paths (X-1): a low precision's error is against the float64 run
    on the same paths, and ORE's EPE is a sampling difference, shown beside it, not a pass or fail."""
    ore = exposure_point(tmp_path / "ore", "ore", "ore:float64", [1., 2., 4.])
    exact = exposure_point(tmp_path / "f64", "jax", "float64", [1., 2.1, 4.])
    low = exposure_point(tmp_path / "f32", "jax", "float32", [1., 2.1, 4.04])
    rows = write_report(tmp_path, [ore, exact, low], 1e-4, 1e-8)["comparisons"]
    assert [r["accuracy"] for r in rows] == ["own paths (X-1)", "reference", "FAIL"]
    assert rows[2]["risk_error"] == pytest.approx(0.01) and rows[2]["basel"] is None
    assert rows[1]["ore_difference"] == pytest.approx(0.025) and rows[2]["ore_difference"] == pytest.approx(0.025)
    assert rows[2]["ore_speedup"] == 2.


@pytest.mark.slow
def test_ores_exposure_document_carries_its_reports_under_the_results_names():
    """The ORE worker's exposure job: ORE's netting-set and trade reports (`ore_exposure_profiles`)
    under the result's profile names, which the snapshot reads as it reads the engine's."""
    from benchmarks.api_comparison import PROFILES, snapshot
    from benchmarks.api_worker import ore_exposure_document
    from tests.support.ore_xva_oracle import NETTING_SET_PROFILE, ore_exposure_profiles

    campaign = _small_exposure()
    schema = RunRequestSchema.model_validate(request_body(campaign, 32, 1, "float64", "inline"))
    document = ore_exposure_document(schema, threads=2)
    reports = ore_exposure_profiles(campaign.market, campaign.trades, campaign.scenarios(32, 1), campaign.pricing,
                                    0.95)
    values = snapshot(document, None)
    for scope, key in [("netting_set", NETTING_SET_PROFILE)] + [(f"trades/{t.trade_id}", t.trade_id)
                                                               for t in campaign.trades]:
        np.testing.assert_array_equal(values[f"{scope}/EPE"], reports[key]["EPE"])
        np.testing.assert_array_equal(values[f"{scope}/PFE_95"], reports[key]["PFE"])
        assert {f"{scope}/{name}" for name in PROFILES} <= set(values)


@pytest.mark.slow
@pytest.mark.parametrize("workload", ["comparison_single", "comparison_portfolio"])
def test_real_http_ore_and_jax_comparison(tmp_path, workload):
    from benchmarks.comparison import main
    from engine.api.job_queue import WorkerLock

    assert main(["--out", str(tmp_path), "--paths", "128", "--backends", "ore", "cpu", "--formats", "float64",
                 "float32", "--workloads", workload, "--repeats", "1", "--timeout", "180"]) == 0
    report = json.loads((tmp_path / "comparison.json").read_text())
    assert report["transport"] == "api" and len(report["points"]) == 3
    assert all(row["accuracy"] == ("reference" if row["implementation"] == "ore" else "PASS") and row["ore_speedup"] > 0
               for row in report["comparisons"])
    for point in report["points"]:
        count = 4 if point["implementation"] == "jax" else 3   # ORE has no first, compiling job
        assert len(point["samples"]) == count
        assert len({s["run_id"] for s in point["samples"]}) == count
        assert all(s["seconds"] > 0 for s in point["samples"])
        if point["implementation"] == "jax":
            assert sum(s["compiles"] for s in point["samples"] if s["phase"] == "repeat") == 0
        # Services must release their isolated worker lock even on Windows.
        with_lock = WorkerLock(Path(point["root"]) / "worker.lock")
        assert with_lock.acquire(wait_seconds=1)
        with_lock.release()
