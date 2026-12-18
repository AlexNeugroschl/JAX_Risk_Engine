"""
The benchmark (`benchmarks.comparison`), a client of the comparison call (decision A-31):

  * the workloads' run requests are the campaigns' (their trades, settings and shocks; the
    exposure workload's simulation), each variant's precision the campaign's case of its format,
    the oracles ORE (a variant or an earlier run) and the engine's float64 on a CPU;
  * the report across seeds: times and speedups as medians, each oracle's verdict, decision A-11's
    reading of VaR and ES over three seeds, problems first; an earlier collection's ORE runs found;
  * a request the benchmark cannot run is refused before any work;
  * the kept American book prices as ORE does (the workload ORE's baseline is timed on);
  * end to end through a local API: the engine and ORE compared, then ORE's runs reused.
"""
import argparse
import dataclasses
import json

import numpy as np
import pytest

from benchmarks import comparison as bench
from engine.api.requests import RunRequestSchema
from engine.precision import Precision
from tests.support.precision_campaigns import comparison


def _small_exposure():
    """The `american_exposure` workload on three of its Americans and its first three dates."""
    from tests.support.precision_campaigns import american_exposure

    campaign = american_exposure()
    trades = tuple(sorted(campaign.trades, key=lambda t: t.maturity_date)[:3])
    return dataclasses.replace(campaign, trades=trades,
                               simulation=dataclasses.replace(campaign.simulation, dates=campaign.simulation.dates[:3]))


@pytest.mark.parametrize("single", [True, False])
def test_a_market_risk_request_keeps_the_workload_and_its_shocks(single):
    campaign = comparison(single)
    body = bench.request_body(campaign, 128, 7)
    request = RunRequestSchema.model_validate(body).check()
    assert request.portfolio == campaign.trades and request.config.pricing == campaign.pricing
    source = body["config"]["market_risk"]["scenarios"]
    levels, h = np.asarray(source["history"]), campaign.horizon_days
    np.testing.assert_allclose(levels[h:] - levels[:-h], np.asarray(campaign.scenarios(128, 7).shifts),
                               rtol=0, atol=1e-16)
    assert source["source"] == "historical" and body["config"]["market_risk"]["batch_size"] == bench.BATCH_SIZE
    assert request.config.precision == Precision()  # each variant sets its own


def test_an_exposure_request_is_the_campaigns_simulation():
    campaign = _small_exposure()
    request = RunRequestSchema.model_validate(bench.request_body(campaign, 128, 5)).check()
    assert request.analytics == ("exposure",) and not request.include_npv_cube
    assert request.portfolio == campaign.trades and request.config.pricing == campaign.pricing
    assert request.config.cam() == campaign.scenarios(128, 5)


def test_variants_take_the_campaigns_precision_and_the_oracles_ore_and_cpu_float64():
    campaign = comparison(True)
    out = bench.variants(["cpu:float64", "gpu:bfloat16"], ore=True)
    assert out["cpu:float64"] == {"backend": "cpu"} and out[bench.ORE] == {"engine": "ore"}
    case = next(c for c in campaign.cases if c.label == "bfloat16")
    assert RunRequestSchema.model_validate(
        {"market": {"asof": "2026-07-30", "currencies": {}}, "analytics": ["npv"],
         "config": {"precision": out["gpu:bfloat16"]["precision"]}}).config.precision.to_dataclass() == case.precision
    assert bench.oracles(["cpu:float64"], True, None) == [bench.ORE, "cpu:float64"]
    assert bench.oracles(["gpu:float32"], False, "run-1") == [{"name": bench.ORE, "run_id": "run-1"}]
    assert bench.unsupported("tpu:float64") and bench.unsupported("tpu:float32") is None


def _document(seconds, speedup, passes, error, var):
    """A comparison document of variants ore, cpu:float64 and gpu:bfloat16, the latter's VaR `var`."""
    timing = lambda s: {"first_seconds": s * 2, "warm_median_seconds": s, "seconds": s}  # noqa: E731
    accuracy = lambda c, o: {"candidate": c, "oracle": o, "passes": passes if c == "gpu:bfloat16" else True,  # noqa: E731
                             "worst_relative_error": error if c == "gpu:bfloat16" else 1e-12, "worst_sigmas": None,
                             "attribution": {"green": True}}
    return {"problems": ["gpu:bfloat16: the bfloat16 products were emulated, not native"],
            "variants": {"ore": {"engine_identity": {"name": "ore"}, "devices": ["cpu"], "timing": timing(100.0)},
                         "cpu:float64": {"engine_identity": {"name": "jax-risk-engine"}, "devices": ["cpu:0"],
                                         "timing": timing(10.0)},
                         "gpu:bfloat16": {"engine_identity": {"name": "jax-risk-engine"}, "devices": ["cuda:0 (H100)"],
                                          "products": {"bfloat16": "native"}, "timing": timing(seconds)}},
            "accuracy": [accuracy(c, o) for o in ("ore", "cpu:float64") for c in ("cpu:float64", "gpu:bfloat16")
                         if c != o],
            "speedups": [{"candidate": "gpu:bfloat16", "oracle": "ore", "speedup": speedup}]}


def _points(vars_=(1.0, 2.0, 3.0), passes=(True, True, False)):
    points = []
    for seed, (var, ok) in enumerate(zip(vars_, passes), start=1):
        document = _document(1.0 + seed, 10.0 * seed, ok, 1e-3 * seed, var)
        runs = [{"variant": n, "repeat": 0, "status": "done", "local_id": f"{n}-{seed}"} for n in document["variants"]]
        points.append({"workload": "american_swaptions", "kind": "market_risk", "paths": 2048, "seed": seed,
                       "status": {"result": document, "runs": runs},
                       "risk": {"ore": {"VaR_99": float(seed)}, "gpu:bfloat16": {"VaR_99": float(seed) + var * 0.01}}})
    return points


def test_the_report_reads_every_seed_and_the_basel_rule():
    rows = {r["variant"]: r for r in bench.summarize(_points(), statistical=0.01)}
    gpu = rows["gpu:bfloat16"]
    assert gpu["warm_seconds"] == 3.0 and gpu["first_seconds"] == 6.0 and gpu["seeds"] == 3
    assert gpu[bench.ORE]["passes"] is False and gpu[bench.ORE]["worst_relative_error"] == pytest.approx(3e-3)
    assert gpu[bench.ORE]["speedup"] == 20.0 and gpu[bench.ORE]["attribution_green"]
    # VaR errors 0.01, 0.02, 0.03 against ORE's spread over seeds (1, 2, 3: std 1): 2.2% > 1%
    assert gpu["basel"]["error_share"] == pytest.approx(np.sqrt((1e-4 + 4e-4 + 9e-4) / 3))
    assert not gpu["basel"]["passes"] and rows["ore"]["basel"] is None
    assert bench.basel(_points()[:2], "gpu:bfloat16", 0.01) is None   # fewer than three seeds


def test_the_report_puts_problems_first(tmp_path):
    points = _points() + [{"workload": "american_swaptions", "paths": 4096, "seed": 1, "error": "timed out",
                           "unsupported": {"tpu:float64": "no float64"}}]
    bench.write_report(tmp_path, points, argparse.Namespace())
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert report.index("## Problems") < report.index("## Results")
    assert "emulated" in report and "timed out" in report and "tpu:float64: no float64" in report
    assert "| american_swaptions | 2048 | gpu:bfloat16 | cuda:0 (H100) | bfloat16 native |" in report
    data = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert data["transport"] == "comparisons" and len(data["points"]) == 4


def test_an_earlier_collections_ore_runs_are_found(tmp_path):
    from demos.benchmark_reporting import atomic_json

    points = _points()
    for point in points:
        point["status"]["result"]["variants"]["ore"]["runs"] = [
            {"repeat": 0, "status": "done", "local_id": f"ore-run-{point['seed']}"}]
    points[2]["status"]["result"]["variants"]["ore"] = {"earlier_run": "older", "runs": []}
    atomic_json(tmp_path / "comparison.json", {"points": points})
    assert bench._earlier_ore(tmp_path) == {("american_swaptions", 2048, 1): "ore-run-1",
                                            ("american_swaptions", 2048, 2): "ore-run-2",
                                            ("american_swaptions", 2048, 3): "older"}


@pytest.mark.parametrize("arguments", [
    ["--variants", "cpu:float32"], ["--variants", "cpu:float128"], ["--variants", "fpga:float32"],
    ["--ore", "--ore-from", "x"], ["--paths", "100"], ["--seeds", "1", "1"], ["--repeats", "-1"]])
def test_a_benchmark_it_cannot_run_is_refused_before_any_work(tmp_path, arguments):
    with pytest.raises(SystemExit) as exc:
        bench.main(["--out", str(tmp_path / "out"), *arguments])
    assert exc.value.code == 2 and not (tmp_path / "out").exists()


@pytest.mark.slow
def test_the_american_book_is_the_generators_and_prices_as_ore():
    """The kept book is a run request as the generator writes it; a few of its trades, the workload's
    market, shocks and settings as they are, equal ORE's historical P&L (ORE as an engine)."""
    from engine.ore.run import run as run_ore
    from engine.run import run
    from tests.support.precision_campaigns import COMPARISON_CAMPAIGNS

    campaign = COMPARISON_CAMPAIGNS["american_swaptions"]()
    assert len(campaign.trades) == 100 and {t.product for t in campaign.trades} == {"american_swaption"}
    assert list(campaign.market.currency("USD").index_curves) == ["USD-SIMINDEX-12M"]
    few = dataclasses.replace(campaign, trades=tuple(sorted(campaign.trades, key=lambda t: t.maturity_date))[::40])
    body = bench.request_body(few, 128, 1)
    ours = run(RunRequestSchema.model_validate(body).check()).market_risk
    theirs = run_ore(RunRequestSchema.model_validate({**body, "engine": "ore"}).check(), threads=4).market_risk
    notional = np.asarray([t.notional for t in few.trades])
    np.testing.assert_allclose(np.asarray(ours.pnl) / notional, theirs.pnl / notional, rtol=0, atol=1e-7)
    assert ours.risk["VaR_99"] == pytest.approx(theirs.risk["VaR_99"], rel=1e-5)


@pytest.mark.slow
def test_the_engine_and_ore_through_a_local_api_then_ores_runs_reused(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    queue = tmp_path / "jobs.sqlite3"
    common = ["--workloads", "comparison_single", "--paths", "128", "--queue", str(queue), "--cpu-devices", "2"]
    assert bench.main(["--out", str(first), *common, "--variants", "cpu:float64", "cpu:float32", "--ore"]) == 0
    data = json.loads((first / "comparison.json").read_text(encoding="utf-8"))
    rows = {r["variant"]: r for r in data["rows"]}
    assert rows["cpu:float64"][bench.ORE]["passes"] and rows["cpu:float32"][bench.CPU_FLOAT64]["passes"]
    assert rows["cpu:float32"][bench.ORE]["speedup"] > 0 and rows["ore"]["engine"] == "ore"
    assert bench.main(["--out", str(second), *common, "--variants", "cpu:float32", "--ore-from", str(first)]) == 0
    rows = {r["variant"]: r for r in json.loads((second / "comparison.json").read_text(encoding="utf-8"))["rows"]}
    assert rows["ore"]["earlier_run"] and rows["cpu:float32"][bench.ORE]["passes"]
    assert "(earlier run)" in (second / "report.md").read_text(encoding="utf-8")
