"""
`dataset/`: cleaning swap repository reports, curves from par quotes, the Weekly Swaps Report
mix, synthetic portfolios and the run requests built from them. Offline: every input is made
here, in the published formats.
"""
import ast
import json
import math
import pathlib
import zipfile

import pandas as pd
import pytest

from dataset import curves, ddr, portfolio, synthetic, wsr

ROOT = pathlib.Path(__file__).resolve().parents[1]
ASOF = "2026-12-11"


def test_the_engine_never_imports_dataset():
    """`dataset` builds on the engine; the engine stands without it."""
    offenders = []
    for path in sorted((ROOT / "engine").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0
                     else [])
            offenders += [f"{path.relative_to(ROOT)} imports {n}" for n in names if n.split(".")[0] == "dataset"]
    assert offenders == []


# --- DDR reports -------------------------------------------------------------------------------

#: The published columns `ddr.clean` reads (a report has about a hundred more).
REPORT_COLUMNS = (
    "Dissemination Identifier", "Original Dissemination Identifier", "Action type", "Event type", "Cleared",
    "Execution Timestamp", "Effective Date", "Expiration Date", "Maturity date of the underlier",
    "Notional amount-Leg 1", "Fixed rate-Leg 1", "Fixed rate-Leg 2", "Option Premium Amount", "Option Premium Currency",
    "Strike Price", "Fixed rate day count convention-leg 1", "Fixed rate day count convention-leg 2",
    "Floating rate reset frequency period-leg 1", "Floating rate reset frequency period-leg 2",
    "Floating rate reset frequency period multiplier-leg 1", "Floating rate reset frequency period multiplier-leg 2",
    "Floating rate payment frequency period-Leg 1", "Floating rate payment frequency period-Leg 2",
    "Floating rate payment frequency period multiplier-Leg 1", "Floating rate payment frequency period multiplier-Leg 2",
    "UPI Underlier Name", "Embedded Option type", "Package indicator", "UPI FISN",
)


def _report_row(ident, fisn, **fields):
    row = dict.fromkeys(REPORT_COLUMNS, "")
    row.update({"Dissemination Identifier": ident, "Action type": "NEWT", "Event type": "TRAD", "UPI FISN": fisn,
                "Execution Timestamp": "2026-12-10T15:00:00Z", "Effective Date": "2026-12-14",
                "Expiration Date": "2031-12-14", "Notional amount-Leg 1": "10,000,000", "Cleared": "I",
                "Package indicator": "FALSE"})
    row.update(fields)
    return row


@pytest.fixture
def report(tmp_path):
    rows = [
        _report_row("1", "NA/Swap OIS USD", **{"Fixed rate-Leg 1": "0.0443", "UPI Underlier Name": "USD-SOFR-COMPOUND",
                                               "Fixed rate day count convention-leg 1": "A004"}),
        _report_row("2", "NA/Swap Fxd Flt EUR", **{"Fixed rate-Leg 2": "0.0317", "Notional amount-Leg 1": "250,000,000+",
                                                   "Floating rate reset frequency period-leg 1": "MNTH",
                                                   "Floating rate reset frequency period multiplier-leg 1": "6"}),
        _report_row("3", "NA/O Opt Epn OIS USD", **{"Strike Price": "0.0451", "Expiration Date": "2028-12-11",
                                                    "Maturity date of the underlier": "2038-12-13",
                                                    "Option Premium Amount": "3,010,000",
                                                    "Option Premium Currency": "USD"}),
        _report_row("4", "NA/Swap Basis USD"),
        _report_row("5", "NA/Swap Fxd Flt USD", **{"Fixed rate-Leg 1": "0.04", "Embedded Option type": "OPET"}),
        _report_row("6", "NA/Swap OIS GBP", **{"Fixed rate-Leg 1": "0.046"}),
        _report_row("7", "NA/Swap OIS GBP", **{"Action type": "EROR", "Original Dissemination Identifier": "6"}),
        _report_row("8", "NA/Swap OIS USD", **{"Action type": "MODI", "Fixed rate-Leg 1": "0.05"}),
        _report_row("9", "NA/Swap Fxd Flt JPY", **{"Fixed rate-Leg 1": "0.01", "Fixed rate-Leg 2": "0.02"}),
    ]
    path = tmp_path / "CFTC_CUMULATIVE_RATES_2026_12_10.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("CFTC_CUMULATIVE_RATES_2026_12_10.csv", pd.DataFrame(rows).to_csv(index=False))
    return path


def test_parse_amount_reads_the_cap_marker():
    assert ddr.parse_amount("783,392,701+") == (783392701.0, True)
    assert ddr.parse_amount("40,000,000") == (40e6, False)
    assert math.isnan(ddr.parse_amount("")[0])


def test_clean_keeps_the_priced_new_trades_and_counts_every_other_row(report):
    cleaned, dropped = ddr.clean(ddr.read_report(report))
    rows = cleaned.set_index("dissemination_id")
    assert list(rows.index) == ["1", "2", "3"]
    assert rows.loc["1", ["product", "style", "currency", "fixed_rate", "index_tenor_months", "day_count_code"]].tolist() \
        == ["swap", "OIS", "USD", 0.0443, 12, "A004"]
    assert rows.loc["2", ["style", "fixed_rate", "index_tenor_months", "notional", "notional_capped"]].tolist() \
        == ["FxdFlt", 0.0317, 6, 250e6, True]
    assert rows.loc["3", ["product", "exercise_date", "maturity_date", "fixed_rate", "premium"]].tolist() \
        == ["european_swaption", "2028-12-11", "2038-12-13", 0.0451, 3.01e6]
    assert dropped == {"product not priced": 1, "embedded option (exercise schedule not published)": 1,
                       "cancelled or terminated later in these files": 1, "lifecycle event (EROR)": 1,
                       "lifecycle event (MODI)": 1, "not one fixed leg": 1}


def test_a_cleaned_table_reads_back_as_written(report, tmp_path):
    cleaned, _ = ddr.clean(ddr.read_report(report))
    path = tmp_path / "clean.csv.gz"
    cleaned.to_csv(path, index=False)
    again = ddr.load_clean([path])
    assert again["dissemination_id"].tolist() == ["1", "2", "3"]
    assert again["exercise_date"].tolist() == ["", "", "2028-12-11"]
    assert again["notional_capped"].tolist() == [False, True, False]


# --- curves ------------------------------------------------------------------------------------

OIS = {0.25: 0.040, 0.5: 0.041, 1.0: 0.042, 2.0: 0.041, 5.0: 0.040, 10.0: 0.042, 30.0: 0.045}
IBOR = {1.0: 0.045, 2.0: 0.044, 5.0: 0.043, 10.0: 0.044, 30.0: 0.046}


def test_a_single_curve_reprices_its_par_quotes():
    curve = curves.bootstrap(OIS)
    for tenor, rate in OIS.items():
        assert curves.par_rate(curve, curve, 0.0, tenor)[0] == pytest.approx(rate, abs=1e-12)
    assert curve.times[0] == 0.0 and list(curve.times) == sorted(curve.times)


def test_a_forwarding_curve_reprices_its_quotes_over_the_discount_curve():
    discount = curves.bootstrap(OIS)
    forward = curves.bootstrap(IBOR, discount)
    for tenor, rate in IBOR.items():
        assert curves.par_rate(discount, forward, 0.0, tenor)[0] == pytest.approx(rate, abs=1e-12)
    assert forward.zero(5.0) > discount.zero(5.0)


def test_par_quotes_are_medians_of_spot_starting_swaps():
    def swap(rate, effective="2026-12-14", maturity="2031-12-14"):
        return {"product": "swap", "currency": "USD", "style": "OIS", "index_tenor_months": 12, "fixed_rate": rate,
                "execution_date": "2026-12-10", "effective_date": effective, "maturity_date": maturity}

    frame = pd.DataFrame([swap(0.040), swap(0.041), swap(0.050), swap(0.030, effective="2027-12-14",
                                                                       maturity="2032-12-14"),
                          swap(0.045, maturity="2033-06-14")])
    assert curves.par_quotes(frame, "USD", "OIS") == {5.0: 0.041}
    assert curves.par_quotes(frame, "USD", "OIS", min_trades=4) == {}


def test_fx_spots_cross_the_ecb_rates_into_usd(tmp_path):
    path = tmp_path / "exr.csv"
    path.write_text("CURRENCY,TIME_PERIOD,OBS_VALUE\nUSD,2026-12-10,1.08\nUSD,2026-12-11,1.10\nGBP,2026-12-11,0.85\n"
                    "USD,2026-12-14,9.99\n", encoding="utf-8")
    spots = curves.fx_spots_from_ecb(path, ["USD", "EUR", "GBP"], ASOF)
    assert spots == {"EURUSD": 1.1, "GBPUSD": pytest.approx(1.10 / 0.85)}


# --- the Weekly Swaps Report -------------------------------------------------------------------

def _wsr_page(mix):
    def table(rows):
        return "<table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"

    ccys = list(next(iter(mix["by_currency"].values())))
    by_ccy = [["Product<sup>1</sup>"] + [f"{c}<sup>3</sup>" if c == "USD" else c for c in ccys] + ["Total"]]
    by_ccy += [[p + ("*" if p == "OTHER" else "")] + [f"{v:,}" for v in row.values()] + ["0"]
               for p, row in mix["by_currency"].items()] + [["TOTAL"] + ["0"] * (len(ccys) + 1)]
    by_tenor = [["Product"] + [f"{b} 4" if b == "0-3" else b for b in wsr.TENOR_BUCKETS] + ["Total"]]
    by_tenor += [[p] + [f"{v:,}" for v in row.values()] + ["0"] for p, row in mix["by_tenor"].items()]
    by_tenor += [["TOTAL"] + ["0"] * 7]
    return ("<h1>Gross Notional Outstanding - Interest Rate (Millions of USD) - 11/20/2026</h1>"
            + table([["Product", "Cleared", "Uncleared", "Total"], ["OIS", "1", "2", "3"]]) + table(by_ccy)
            + table(by_tenor))


def test_the_weekly_swaps_report_page_parses_to_its_mix():
    mix = wsr.parse(_wsr_page(wsr.DEFAULT_MIX))
    assert mix["report_date"] == "2026-11-20"
    assert mix["by_currency"] == wsr.DEFAULT_MIX["by_currency"]
    assert mix["by_tenor"] == wsr.DEFAULT_MIX["by_tenor"]


def test_other_currencies_take_the_reports_other_share():
    shares = synthetic.currency_weights(wsr.DEFAULT_MIX, "OIS", ("CAD", "CHF"))
    row = wsr.DEFAULT_MIX["by_currency"]["OIS"]
    assert sum(shares.values()) == pytest.approx(1.0)
    assert shares["CAD"] == pytest.approx(row["Other"] / 2 / sum(row.values()))
    assert "Other" not in shares


# --- synthetic portfolios ----------------------------------------------------------------------

#: A mix of swaptions and overnight swaps only, so a small portfolio holds every option style.
OPTIONS_MIX = {"by_currency": {"OIS": {"USD": 1.0, "EUR": 1.0}, "Swaption": {"USD": 2.0, "EUR": 1.0}},
               "by_tenor": {p: dict.fromkeys(wsr.TENOR_BUCKETS, 1.0) for p in ("OIS", "Swaption")}}


def _spec(trades=60, seed=3, mix=OPTIONS_MIX):
    return synthetic.Spec(trades=trades, asof=ASOF, seed=seed, mix=mix, other_currencies=(),
                          option_styles={"european_swaption": 1, "bermudan_swaption": 1, "american_swaption": 1})


def test_a_synthetic_portfolio_is_reproducible_from_its_seed():
    market = synthetic.synthetic_market(ASOF, ["USD", "EUR"])
    first = synthetic.generate(_spec(), market)
    assert first == synthetic.generate(_spec(), market)
    assert first != synthetic.generate(_spec(seed=4), market)


def test_every_synthetic_trade_is_accepted_by_the_engine(tmp_path):
    market = synthetic.synthetic_market(ASOF, ["USD", "EUR"])
    trades = synthetic.generate(_spec(), market)
    target = portfolio.write_request("small", market, trades, synthetic.manifest(_spec(), "synthetic"),
                                     out_dir=tmp_path, log=lambda *_: None)
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["trades"] == 60 and manifest["refused_by_engine"] == {}
    assert set(manifest["by_product"]) == {"swap", "european_swaption", "bermudan_swaption", "american_swaption"}
    request = json.loads((target / "request.json").read_text(encoding="utf-8"))
    assert request["analytics"] == ["npv"] and len(request["portfolio"]) == 60


def test_the_default_mix_needs_a_market_in_each_of_its_currencies():
    with pytest.raises(ValueError, match="CAD"):
        synthetic.generate(synthetic.Spec(trades=5, asof=ASOF, other_currencies=("CAD",)),
                           synthetic.synthetic_market(ASOF, ["USD", "EUR", "GBP", "JPY", "AUD"]))


def test_a_trade_the_engine_refuses_is_counted_not_written():
    market = synthetic.synthetic_market(ASOF, ["USD"])
    good = synthetic.generate(_spec(trades=3, mix={"by_currency": {"OIS": {"USD": 1}},
                                                    "by_tenor": {"OIS": {"12-24": 1}}}), market)
    bad = dict(good[0], trade_id="bad", maturity_date="2026-12-01")
    american = {"trade_type": "american_swaption", "trade_id": "one-day-window", "notional": 1e6, "fixed_rate": 0.04,
                "payer": True, "currency": "USD", "effective_date": "2027-12-15", "maturity_date": "2028-12-15",
                "first_exercise_date": "2027-12-15", "last_exercise_date": "2027-12-15"}
    kept, refused, examples = portfolio.check_trades(market, good + [bad, american])
    assert [t["trade_id"] for t in kept] == [t["trade_id"] for t in good]
    assert sum(refused.values()) == 2
    assert refused["no calibration helper on the default reference grid"] == 1


# --- DDR trades --------------------------------------------------------------------------------

def test_ddr_trades_fill_the_fixings_of_coupons_fixed_before_the_asof_date(report):
    cleaned, _ = ddr.clean(ddr.read_report(report))
    market = synthetic.synthetic_market(ASOF, ["USD", "EUR"])
    trades, skipped, filled = portfolio.ddr_trades(cleaned, market, seed=0)
    by_id = {t["trade_id"]: t for t in trades}
    assert set(by_id) == {"ddr-1", "ddr-2", "ddr-3"}
    # Executed on 2026-12-10, starting at spot on 2026-12-14: the first coupon fixed on 12-10.
    assert by_id["ddr-1"]["fixings"] == {"2026-12-10": market["currencies"]["USD"]["index_curves"][
        "USD-SIMINDEX-12M"]["rates"][0]}
    assert by_id["ddr-3"]["effective_date"] == "2028-12-13" and "fixings" not in by_id["ddr-3"]
    assert filled["direction"] == 3 and filled["capped notional kept at the cap"] == 1
    kept, refused, _ = portfolio.check_trades(market, trades)
    assert len(kept) == 3 and not refused


@pytest.mark.slow
def test_a_built_request_prices(report, tmp_path):
    """End to end: a request with every product prices to finite values (`engine.run.run`)."""
    from engine.api.requests import RunRequestSchema
    from engine.run import run

    cleaned, _ = ddr.clean(ddr.read_report(report))
    market = synthetic.synthetic_market(ASOF, ["USD", "EUR"])
    trades = synthetic.generate(_spec(trades=8, seed=11), market) + portfolio.ddr_trades(cleaned, market, seed=0)[0]
    target = portfolio.write_request("priced", market, trades, {}, out_dir=tmp_path, log=lambda *_: None)
    request = json.loads((target / "request.json").read_text(encoding="utf-8"))
    result = run(RunRequestSchema.model_validate(request).check())
    values = list(result.portfolio.base_npv_per_trade)
    assert len(values) == len(request["portfolio"]) and all(math.isfinite(v) for v in values)
