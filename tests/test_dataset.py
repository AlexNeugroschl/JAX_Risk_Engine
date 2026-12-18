"""
`dataset/`: the synthetic markets, books and run requests, and the reading of the public data
behind them. Offline: the generator reads its committed statistics, and the readers read data
made here in the published formats.
"""
import ast
import io
import json
import math
import pathlib
import zipfile

import numpy as np
import ORE
import pandas as pd
import pytest

from dataset import CURRENCIES, __main__ as command, calibrate, curves, market, reference, request, trades
from engine.instruments.schedules import SWAP_CALENDAR
from engine.run import ANALYTICS

ROOT = pathlib.Path(__file__).resolve().parents[1]
ASOF = reference()["asof"]
EVERY_STYLE = dict.fromkeys(trades.STYLES, 1.0)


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


# --- curves ------------------------------------------------------------------------------------

OIS = {0.25: 0.040, 0.5: 0.041, 1.0: 0.042, 2.0: 0.041, 5.0: 0.040, 10.0: 0.042, 30.0: 0.045}
IBOR = {1.0: 0.045, 2.0: 0.044, 5.0: 0.043, 10.0: 0.044, 30.0: 0.046}


def test_a_bootstrapped_curve_reprices_its_par_quotes():
    discount = curves.bootstrap(OIS)
    forward = curves.bootstrap(IBOR, discount)
    for tenor, rate in OIS.items():
        assert curves.par_rate(discount, discount, 0.0, tenor) == pytest.approx(rate, abs=1e-12)
    for tenor, rate in IBOR.items():
        assert curves.par_rate(discount, forward, 0.0, tenor) == pytest.approx(rate, abs=1e-12)


def test_a_curve_discounts_as_the_engines_zero_curve():
    from engine.market_data.curves import ZeroCurve, discount
    from engine.market_data.market import ZeroCurveConfig

    curve = market.simulate(ASOF, 1, "random").curve("USD")
    times = np.array([0.0, 0.1, 0.25, 3.7, 29.0, 40.0, 47.5])
    theirs = discount(ZeroCurve.from_config(ZeroCurveConfig(list(curve.times), list(curve.rates))), times)
    np.testing.assert_allclose(curve.df(times), np.asarray(theirs), rtol=1e-12)


def test_the_svensson_fit_recovers_a_svensson_curve():
    times = np.array([0.1, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30])
    rates = curves.svensson((0.04, -0.01, 0.02, 0.015, 1.5, 9.0), times)
    np.testing.assert_allclose(curves.svensson(curves.fit_svensson(times, rates), times), rates, atol=2e-4)


# --- markets -----------------------------------------------------------------------------------

def test_the_base_market_is_the_reference_days():
    base = market.simulate(ASOF, seed=3)
    for ccy in CURRENCIES:
        np.testing.assert_allclose(base.rates(ccy)[0], curves.svensson(reference()["curves"][ccy]["discount"],
                                                                       market.PILLARS), atol=1e-12)
    assert base.fx_spots() == pytest.approx(reference()["fx_spots"])
    assert base.wire() == market.simulate(ASOF, seed=4).wire()


def test_random_markets_are_plausible_distinct_and_reproducible():
    states = [market.simulate(ASOF, seed, "random") for seed in range(60)]
    assert all(market.market_problems(s) == [] for s in states)
    assert market.simulate(ASOF, 7, "random").wire() == states[7].wire()
    slopes = np.array([s.rates("USD")[0, 8] - s.rates("USD")[0, 4] for s in states])     # 10y less 2y
    assert (slopes < -0.002).any() and (slopes > 0.002).any()


def test_an_implausible_market_is_named():
    base = market.simulate(ASOF)
    base.factors = base.factors + np.eye(len(base.factors[0]))[0] * 0.5
    falling = np.linspace(0.02, 0.001, 11)[:, None] * np.ones(7)
    bad = market.SyntheticMarket(ASOF, "base", 0, base.dates, base.factors, {**base.volatilities, "EUR": falling})
    problems = " ".join(market.market_problems(bad))
    assert "USD discount" in problems and "EUR: the swaption variance falls with expiry" in problems


def test_a_history_ends_today_and_moves_as_the_real_curves_did():
    """Daily volatility, correlation, fat tails and clustering over forty simulated years."""
    dynamics = reference()["dynamics"]
    histories = [market.simulate(ASOF, seed, days=2600) for seed in range(4)]
    assert histories[0].wire() == market.simulate(ASOF).wire()
    dates = [ORE.Date(int(s)) for s in histories[0].dates[-300:]]
    assert dates == sorted(dates) and all(SWAP_CALENDAR.isBusinessDay(d) for d in dates)
    moves = np.concatenate([np.diff(h.factors, axis=0) for h in histories])
    np.testing.assert_allclose(moves.std(axis=0) / dynamics["daily_volatility"], 1.0, atol=0.15)
    np.testing.assert_allclose(np.corrcoef(moves, rowvar=False), dynamics["correlation"], atol=0.12)
    scaled = moves / moves.std(axis=0)
    assert np.all((scaled ** 4).mean(axis=0) > 3.5)
    squares = np.diff(histories[0].factors, axis=0)[:, 0] ** 2
    assert np.corrcoef(squares[1:], squares[:-1])[0, 1] > 0.03


def test_a_market_needs_a_business_day():
    with pytest.raises(ValueError, match="not a TARGET business day"):
        market.simulate("2026-12-12")


# --- books -------------------------------------------------------------------------------------

def _book(count, seed=0, state="base", **options):
    spec = trades.BookSpec(trades=count, seed=seed, **options)
    today = market.simulate(ASOF, seed, state, trades.history_days(spec.max_age_years))
    return trades.generate(spec, today), today


def test_a_book_is_reproducible_complete_and_alive():
    books, today = _book(400, styles=EVERY_STYLE)
    assert books == _book(400, styles=EVERY_STYLE)[0] != _book(400, seed=1, styles=EVERY_STYLE)[0]
    book, = books
    assert len(book) == len({t["trade_id"] for t in book}) == 400
    assert {t["trade_type"] for t in book} == {"swap", *trades.STYLES}
    assert {t["currency"] for t in book} == set(CURRENCIES)
    for t in book:
        ends = t.get("exercise_date") or t.get("first_exercise_date") or t.get("exercise_dates", [t["maturity_date"]])[0]
        assert ends > ASOF and t["notional"] > 0.0


def test_a_swaps_past_fixings_are_the_histories():
    """Every floating coupon fixed before today and still unpaid has its fixing, read off the
    simulated curve of that day."""
    (book,), today = _book(300, products=("OIS", "Fixed-Float"))
    old = [t for t in book if t["effective_date"] < ASOF]
    assert old and all(t.get("fixings") for t in old)
    for t in old[:20]:
        for day, rate in t["fixings"].items():
            assert day < ASOF
            curve = today.curve(t["currency"], t["index_tenor_months"],
                                today.day_index(market.ore_date(day).serialNumber()))
            tau = t["index_tenor_months"] / 12
            assert rate == pytest.approx((1 / curve.df(tau) - 1) / tau, abs=1e-8)


def test_short_swaps_are_far_larger_than_long_ones():
    (book,), _ = _book(3000, products=("OIS",), currencies=("USD",), max_age_years=0.0)
    years = np.array([(market.ore_date(t["maturity_date"]) - market.ore_date(t["effective_date"])) / 365 for t in book])
    size = np.array([t["notional"] for t in book])
    assert np.median(size[years < 0.3]) > 10 * np.median(size[years > 10])


def test_the_books_notional_is_shared_as_the_cftcs():
    """By product and currency, over the mean sizes the counts were derived from."""
    spec = trades.BookSpec(trades=1)
    shares = trades.cell_shares(spec)
    outstanding = reference()["outstanding"]["by_currency"]
    assert sum(shares.values()) == pytest.approx(1.0)
    rng = np.random.default_rng(5)
    notional = {cell: s * trades._living(rng, spec, *cell, 20000)["usd"].mean() for cell, s in shares.items()}
    total, real = sum(notional.values()), sum(v for row in outstanding.values() for v in row.values())
    for (product, ccy), value in notional.items():
        assert value / total == pytest.approx(outstanding[product][ccy] / real, rel=0.15, abs=0.002)


def test_trades_are_split_over_counterparties_that_lean():
    books, _ = _book(600, counterparties=5, products=("OIS",))
    assert sum(map(len, books)) == 600 and all(books)
    assert all(t["trade_id"].startswith(f"cp{i + 1:03d}-") for i, book in enumerate(books) for t in book)
    payers = [np.mean([t["payer"] for t in book]) for book in books]
    assert max(payers) - min(payers) > 0.1


@pytest.mark.parametrize("options, message", [
    ({"trades": 0}, "at least 1"), ({"trades": 5, "currencies": ("CHF",)}, "currencies must be some of"),
    ({"trades": 5, "styles": {"asian_swaption": 1.0}}, "styles must be some of"),
    ({"trades": 5, "max_age_years": -1.0}, "must not be negative"),
    ({"mix": {"bond": 5}}, "mix must name some of"), ({"mix": {"swap": -1}}, "whole numbers"),
    ({"mix": {"swap": 2.5}}, "whole numbers"), ({"mix": {"swap": 0}}, "at least 1"),
    ({"mix": {"swap": 5}, "trades": 6}, "give one of them")])
def test_a_book_that_cannot_be_made_is_refused(options, message):
    with pytest.raises(ValueError, match=message):
        trades.BookSpec(**options)


def test_a_mix_gives_exactly_the_trades_asked_for(tmp_path):
    command.main(["build", "--mix", "swap=50,european=30,american=20,bermudan=0", "--counterparties", "2",
                  "--out", str(tmp_path)])
    built = tmp_path / "swap50_european30_american20_bermudan0_base_seed0"
    manifest = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["book"]["by_product"] == {"swap": 50, "european_swaption": 30, "american_swaption": 20}
    assert manifest["settings"]["trades"] == 100 and "products" not in manifest["settings"]
    book = [t for path in built.glob("request*.json") for t in json.loads(path.read_text(encoding="utf-8"))["portfolio"]]
    assert len({t["trade_id"] for t in book}) == 100
    assert len({t["currency"] for t in book}) > 1


@pytest.mark.parametrize("arguments, message", [
    (["--mix", "swap=5", "--trades", "5"], "leave out --trades"),
    (["--mix", "swap=5", "--styles", "american=1"], "leave out --styles"),
    (["--mix", "swap=half"], "whole number"), (["--mix", "swap=5,swap=6"], "once")])
def test_a_mix_that_is_unclear_is_refused(arguments, message, capsys):
    with pytest.raises(SystemExit):
        command.main(["build", *arguments])
    assert message in capsys.readouterr().err


# --- requests ----------------------------------------------------------------------------------

@pytest.mark.parametrize("analytics", [(a,) for a in ANALYTICS] + [tuple(ANALYTICS)])
def test_every_analytic_gets_the_configuration_it_needs(analytics, tmp_path):
    """The engine admits the request: nothing it needs is missing, nothing is there unread."""
    command.main(["build", "--trades", "30", "--styles", "european=1,bermudan=1,american=1", "--samples", "64",
                  "--analytics", ",".join(analytics), "--max-age-years", "2", "--name", "book", "--out", str(tmp_path)])
    body = json.loads((tmp_path / "book" / "request.json").read_text(encoding="utf-8"))
    assert body["analytics"] == list(analytics)
    assert ("portfolio" in body) == (analytics != ("calibration",))
    request.RunRequestSchema.model_validate(body).check()


def test_an_option_calibrates_on_its_own_index():
    """One swap index per pricing engine: the options' own where they share it."""
    (usd,), today = _book(8, products=("Swaption",), currencies=("USD",), styles={"american_swaption": 1.0})
    (mixed,), _ = _book(40, products=("Swaption",), currencies=("USD", "EUR"), styles={"american_swaption": 1.0})
    assert request.run_config(("npv",), today, usd)["pricing"] == {
        "american": {"reversion": request.REVERSION, "swap_index": {"index_tenor_months": 12}}}
    assert request.run_config(("npv",), today, mixed)["pricing"] == {"american": {"reversion": request.REVERSION}}


@pytest.mark.slow
def test_ore_prices_a_generated_book_as_the_engine_does():
    """A generated USD book runs through ORE's historical VaR as written (ORE as an engine): an old swap with its
    fixing, and an option of each style on the 12M index, on curves whose pillars are dates. One
    setting is the test's: ORE's optimizer stops short of 1e-4 on some far out-of-the-money
    swaptions and fails the run, where the engine's fit is exact."""
    from engine.ore.run import run as run_ore
    from engine.run import run

    (book,), today = _book(0, mix={"swap": 2, **dict.fromkeys(trades.STYLES, 2)}, currencies=("USD",))
    assert any(t.get("fixings") for t in book)
    body = request.build_request(today, book, ("market_risk",))
    scenarios = body["config"]["market_risk"]["scenarios"]
    for field in ("history", "dates"):
        scenarios[field] = scenarios[field][-(40 + request.RISK_HORIZON_DAYS):]
    body["config"]["market_risk"]["quantiles"] = [0.9]
    for engine in body["config"]["pricing"].values():
        engine["bootstrap_tolerance"] = 1e-3
    schema = request.RunRequestSchema.model_validate(body)
    ore = request.RunRequestSchema.model_validate({**body, "engine": "ore"})
    ours, theirs = run(schema.check()).market_risk, run_ore(ore.check()).market_risk
    notional = np.array([t["notional"] for t in book])
    np.testing.assert_allclose(np.asarray(ours.base_npv_per_trade) / notional,
                               np.asarray(theirs.base_npv_per_trade) / notional, rtol=0, atol=1e-11)
    np.testing.assert_allclose(np.asarray(ours.pnl) / notional, theirs.pnl / notional, rtol=0, atol=1e-9)
    assert ours.risk["VaR_90"] == pytest.approx(theirs.risk["VaR_90"], rel=1e-8)


def test_the_rate_and_fx_correlations_are_a_correlation_matrix():
    models = request._simulation_models(CURRENCIES)
    names = [f"IR:{c}" for c in CURRENCIES] + [f"FX:{c}USD" for c in CURRENCIES if c != "USD"]
    matrix = np.eye(len(names))
    for c in models["correlations"]:
        i, j = names.index(c["factor1"]), names.index(c["factor2"])
        matrix[i, j] = matrix[j, i] = c["value"]
    assert np.linalg.eigvalsh(matrix)[0] > 0.0 and len(models["correlations"]) == 21


def test_one_request_is_written_per_counterparty(tmp_path):
    arguments = ["build", "--trades", "40", "--max-age-years", "1", "--name", "book", "--out", str(tmp_path)]
    command.main(arguments + ["--counterparties", "3"])
    manifest = json.loads((tmp_path / "book" / "manifest.json").read_text(encoding="utf-8"))
    assert list(manifest["requests"]) == ["request_cp001.json", "request_cp002.json", "request_cp003.json"]
    assert sum(manifest["requests"].values()) == manifest["book"]["trades"] == 40
    command.main(arguments)
    assert [p.name for p in (tmp_path / "book").glob("request*.json")] == ["request.json"]


def test_many_markets_are_written_one_per_line(tmp_path):
    path = tmp_path / "markets.jsonl"
    command.main(["markets", "--count", "5", "--seed", "10", "--out", str(path)])
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines == [market.simulate(ASOF, seed, "random").wire() for seed in range(10, 15)]
    for body in lines:
        request.MarketSchema.model_validate(body).to_dataclass()


@pytest.mark.slow
def test_new_swaps_are_worth_nothing_and_every_option_prices():
    """Through the engine: swaps struck today are at par, so the curves, conventions and strikes
    agree with its own; and options of every style calibrate and price on random markets."""
    from engine.run import run

    def values(body):
        result = run(request.RunRequestSchema.model_validate(body).check())
        fx = body["market"]["fx_spots"]
        usd = [t["notional"] * fx.get(t["currency"] + "USD", 1.0) for t in body["portfolio"]]
        return np.array(result.portfolio.base_npv_per_trade) / usd

    (book,), today = _book(60, products=("OIS", "Fixed-Float"), max_age_years=0.0)
    assert np.abs(values(request.build_request(today, book))).max() < 5e-4
    for seed in (2, 8, 63):                     # low rates: these needed another solver until I-131
        (book,), today = _book(25, seed, "random", products=("Swaption",), max_age_years=2.0,
                               styles=dict(zip(trades.STYLES, (1, 3, 3))))
        value = values(request.build_request(today, book))
        assert np.all(np.isfinite(value)) and np.abs(value).max() < 1.0


# --- reading the public data -------------------------------------------------------------------

def _report(path, rows):
    defaults = dict.fromkeys((
        "Original Dissemination Identifier", "Maturity date of the underlier", "Fixed rate-Leg 1", "Fixed rate-Leg 2",
        "Strike Price", "Embedded Option type", "Floating rate reset frequency period-leg 1",
        "Floating rate reset frequency period-leg 2", "Floating rate reset frequency period multiplier-leg 1",
        "Floating rate reset frequency period multiplier-leg 2"), "")
    defaults.update({"Action type": "NEWT", "Event type": "TRAD", "Execution Timestamp": "2026-12-10T15:00:00Z",
                     "Effective Date": "2026-12-14", "Expiration Date": "2031-12-14",
                     "Notional amount-Leg 1": "10,000,000"})
    frame = pd.DataFrame([{**defaults, "Dissemination Identifier": str(i), **row} for i, row in enumerate(rows)])
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("report.csv", frame.to_csv(index=False))
    return path


def test_the_trade_reports_are_read_to_new_priced_trades(tmp_path):
    kept = calibrate.read_trades([_report(tmp_path / "r.zip", [
        {"UPI FISN": "NA/Swap OIS USD", "Fixed rate-Leg 1": "0.0443"},
        {"UPI FISN": "NA/Swap Fxd Flt EUR", "Fixed rate-Leg 2": "0.0317", "Notional amount-Leg 1": "250,000,000+",
         "Floating rate reset frequency period-leg 1": "MNTH",
         "Floating rate reset frequency period multiplier-leg 1": "6"},
        {"UPI FISN": "NA/O Opt Epn OIS USD", "Strike Price": "0.0451", "Expiration Date": "2028-12-11",
         "Maturity date of the underlier": "2038-12-13"},
        {"UPI FISN": "NA/Swap Basis USD"},
        {"UPI FISN": "NA/Swap OIS USD", "Fixed rate-Leg 1": "0.04", "Embedded Option type": "OPET"},
        {"UPI FISN": "NA/Swap OIS GBP", "Fixed rate-Leg 1": "0.046"},
        {"UPI FISN": "NA/Swap OIS GBP", "Action type": "EROR", "Original Dissemination Identifier": "5"},
        {"UPI FISN": "NA/Swap OIS USD", "Fixed rate-Leg 1": "0.04", "Effective Date": "2025-01-02"},
    ])])
    assert kept[["kind", "currency", "notional", "rate", "option"]].values.tolist() == [
        ["OIS", "USD", 10e6, 0.0443, False], ["Fixed-Float", "EUR", 250e6, 0.0317, False],
        ["OIS", "USD", 10e6, 0.0451, True]]
    assert kept["index_months"].iloc[1] == 6
    assert kept["length"].iloc[2] == pytest.approx(10.0, abs=0.02) and kept["lag_days"].iloc[2] == 732


def test_the_cftc_page_is_read_to_its_totals():
    numbers = "".join(f"<tr><td>{p}</td>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for p, row in (
        ("Basis", ("9", "9", "9", "9")), ("Fixed-Float", ("2,056", "63,855", "66", "3,355")),
        ("OIS", ("103,093", "43,444", "31,472", "14,976")), ("Swaption", ("15,538", "9,050", "2,526", "1,491"))))
    tenors = "".join(f"<tr><td>{p}</td>" + "<td>1,000</td>" * 6 + "</tr>" for p in ("Fixed-Float", "OIS", "Swaption"))
    totals = calibrate.outstanding(
        "<h1>Gross Notional Outstanding - Interest Rate (Millions of USD) - 11/20/2026</h1>"
        f"<table><tr><td>IRS by Product &amp; Major Currency</td></tr>{numbers}</table>"
        f"<table><tr><td>IRS by Product &amp; Tenor</td></tr>{tenors}</table>")
    assert totals["report_date"] == "2026-11-20"
    assert totals["by_currency"]["OIS"] == {"USD": 103093e6, "EUR": 43444e6, "GBP": 31472e6, "JPY": 14976e6}
    assert totals["by_tenor_months"]["Swaption"] == dict.fromkeys(("0-3", "3-6", "6-12", "12-24", "24-60", "60+"), 1e9)


def test_a_worksheet_is_read_with_the_standard_library():
    main = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("xl/workbook.xml", f'<workbook {main} xmlns:r="{rel}"><sheets>'
                                            '<sheet name="4. spot curve" r:id="rId2"/></sheets></workbook>')
        archive.writestr("xl/_rels/workbook.xml.rels", '<Relationships><Relationship Id="rId2" '
                                                       'Target="worksheets/sheet9.xml"/></Relationships>')
        archive.writestr("xl/worksheets/sheet9.xml", f'<worksheet {main}><sheetData><row r="4"><c r="A4" t="s"><v>0</v>'
                                                     '</c><c r="B4"><v>0.5</v></c></row></sheetData></worksheet>')
    assert calibrate._xlsx_sheet(buffer.getvalue(), "4. spot curve") == [{"B": "0.5"}]


def test_the_volatility_fit_keeps_a_finite_kurtosis():
    rng = np.random.default_rng(0)
    alpha, beta, dof = calibrate._garch_t_fit([rng.standard_t(5, size=1500) * np.exp(np.sin(np.arange(1500) / 80))])
    growth = 3 * (dof - 2) / (dof - 4) * alpha ** 2 + 2 * alpha * beta + beta ** 2
    assert alpha > 0.0 and dof > 4.0 and growth <= calibrate.MAX_FOURTH_MOMENT_GROWTH + 1e-9
    assert math.isfinite(growth)
