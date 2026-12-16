"""
Rebuilds `dataset/reference.json`, the statistics of real markets and real trades the generator
draws from: `python -m dataset calibrate`. Needed only to refresh them; building a dataset reads
the committed file and downloads nothing.

Every input is public, downloaded into `dataset/data/raw/` (gitignored) and reduced to aggregates.
No published trade, and no day of any published curve, is kept.

| Statistic | Source |
|---|---|
| Today's curves (Svensson), index basis | Median par rates of new spot-starting swaps on the last day, DTCC |
| Trade length, size, start lag, index, swaption expiry and underlying, moneyness | The window's new trades, DTCC |
| Gross notional by product and currency | CFTC Weekly Swaps Report |
| How curves move: principal components, volatility, clustering, tails, correlation | US Treasury par yields, ECB AAA Svensson parameters, Bank of England OIS, Japan MOF yields |
| FX spots and moves | ECB reference rates |
| ATM swaption volatility, USD and EUR | ORE's example markets (`VOL_FILES`), averaged |

Government curves stand in for swap curves in how rates move (not in their level) outside GBP: no
free daily swap-curve history exists.
"""
import collections
import datetime as dt
import html
import io
import json
import re
import urllib.error
import urllib.request
import xml.etree.ElementTree as ElementTree
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, signal, special

from dataset import CURRENCIES, RAW_DIR, REFERENCE_PATH
from dataset.curves import Curve, bootstrap, fit_svensson, par_rate, svensson

ROOT = Path(__file__).resolve().parents[1]
#: A generic client name: nothing about the user goes to the sources.
USER_AGENT = "Mozilla/5.0 (compatible; jax-risk-engine-dataset/0.2)"

DTCC_URL = "https://pddata.dtcc.com/ppd/api/report/cumulative/cftc/CFTC_CUMULATIVE_RATES_{:%Y_%m_%d}.zip"
CFTC_URL = "https://www.cftc.gov/MarketReports/SwapsReports/L2IRSGrossExp.html"
TREASURY_URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
                "{0}/all?type=daily_treasury_yield_curve&field_tdr_date_value={0}&page&_format=csv")
ECB_URL = "https://data-api.ecb.europa.eu/service/data/{}?startPeriod={}&endPeriod={}&format=csvdata&detail=dataonly"
BOE_URL = "https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/oisddata.zip"
MOF_URLS = ("https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/historical/jgbcme_all.csv",
            "https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/jgbcme.csv")

#: ORE example markets with plausible ATM normal grids, one date each. (ORE's GBP grids are its
#: EUR ones with noise, so GBP has no anchor of its own.)
VOL_FILES = {
    "AmericanMonteCarlo/Input/market.txt": ("2022-01-31", ("USD", "EUR")),
    "Legacy/Example_45/Input/market.txt": ("2022-09-26", ("USD",)),
    "CurveBuilding/Input/market_sabr.csv": ("2024-03-19", ("USD",)),
    "ExposureWithCollateral/Input/FirstMpor/marketdata.csv": ("2024-06-11", ("USD", "EUR")),
    "InitialMargin/Input/Dim2/marketdata.csv": ("2025-02-10", ("USD", "EUR")),
    "AmericanMonteCarlo/Input/fx_localvol/market.txt": ("30-09-2025", ("USD", "EUR")),
}
OPTION_TENORS = ("1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y")
SWAP_TENORS = ("1Y", "2Y", "5Y", "10Y", "15Y", "20Y", "30Y")

#: Tenors (years) the curve moves are measured at, and the principal components kept.
FACTOR_TENORS = (1, 2, 3, 5, 7, 10, 20, 30)
COMPONENTS = 3
#: The bound that keeps the fitted GARCH's kurtosis finite (it is below one; see `_garch_t_fit`).
MAX_FOURTH_MOMENT_GROWTH = 0.98
#: Correlations are of moves over this many days: markets close at different hours.
CORRELATION_DAYS = 5

QUOTE_TENORS = (1 / 12, 0.25, 0.5, 0.75, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30)
#: Trade length buckets (years), and the swaption expiry and underlying buckets.
LENGTHS = (0.0, 0.27, 0.52, 1.05, 2.05, 5.05, 10.1, 20.1, 31.0)
EXPIRIES = (0.02, 0.26, 0.51, 1.05, 2.05, 5.05, 10.1, 20.1)
UNDERLYINGS = (0.9, 1.1, 2.1, 5.1, 10.1, 20.1, 31.0)
QUANTILES = (0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98)
#: A statistic is measured on at least this many trades, or pooled over the currencies.
MIN_TRADES = 50
#: An index tenor is kept for a currency from this share of its fixed-float swaps.
MIN_INDEX_SHARE = 0.05


# --- downloads ---------------------------------------------------------------------------------

def _download(name: str, url: str, refresh: bool) -> Optional[Path]:
    path = RAW_DIR / name
    if path.exists() and not refresh:
        return path
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = response.read()
    except urllib.error.HTTPError as exc:
        print(f"{name}: not available ({exc.code})")
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    print(f"{name} ({len(payload) / 1e6:.1f} MB)")
    return path


# --- daily curve histories ---------------------------------------------------------------------

def _xlsx_sheet(workbook: bytes, sheet: str) -> List[Dict[str, str]]:
    """A worksheet's rows as `{column letters: raw value}`, with the standard library."""
    main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    relation = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    with zipfile.ZipFile(io.BytesIO(workbook)) as archive:
        book = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        ident = next(s.get(relation) for s in book.iter(main + "sheet") if s.get("name").strip() == sheet)
        links = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        target = next(link.get("Target") for link in links if link.get("Id") == ident).lstrip("/")
        rows = []
        for _, row in ElementTree.iterparse(archive.open(target if target.startswith("xl/") else "xl/" + target)):
            if row.tag == main + "row":
                rows.append({re.sub(r"\d", "", c.get("r")): c.findtext(main + "v") for c in row
                             if c.get("t") != "s" and c.findtext(main + "v") is not None})
                row.clear()
    return rows


def _boe_zero_curves(path: Path) -> pd.DataFrame:
    """Bank of England OIS spot curves (continuously compounded) at `FACTOR_TENORS` since 2016; the
    30-year point reads the longest published, 25 years."""
    frames = []
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if "2009 to 2015" in name:
                continue                        # another layout, before the window
            rows = _xlsx_sheet(archive.read(name), "4. spot curve")
            header = next(r for r in rows if sum(v in ("1", "2", "3", "5") for v in r.values()) >= 4)
            columns = {c: float(v) for c, v in header.items()}
            data = {}
            for row in rows:
                if "A" in row and len(row) > 5 and row is not header and float(row["A"]) > 30000:
                    day = dt.date(1899, 12, 30) + dt.timedelta(int(float(row["A"])))
                    data[day] = {columns[c]: float(v) / 100.0 for c, v in row.items() if c in columns}
            frames.append(pd.DataFrame.from_dict(data, orient="index"))
    frame = pd.concat(frames).sort_index()
    return pd.DataFrame({t: frame[float(min(t, 25))] for t in FACTOR_TENORS}).dropna()


def _zeros_from_par(frame: pd.DataFrame) -> pd.DataFrame:
    """Zero rates at `FACTOR_TENORS` from semiannual bond par yields (decimal)."""
    annual = (1.0 + frame / 2.0) ** 2 - 1.0
    rows = {}
    for day, row in annual.dropna().iterrows():
        curve = bootstrap({float(t): float(r) for t, r in row.items()})
        rows[day] = np.interp(FACTOR_TENORS, curve.times, curve.rates)
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(FACTOR_TENORS))


def curve_histories(start: dt.date, end: dt.date, refresh: bool) -> Dict[str, pd.DataFrame]:
    """Daily zero curves per currency at `FACTOR_TENORS`, indexed by date."""
    treasury = []
    for year in range(start.year, end.year + 1):
        frame = pd.read_csv(_download(f"treasury/{year}.csv", TREASURY_URL.format(year), refresh))
        frame.index = pd.to_datetime(frame["Date"], format="%m/%d/%Y").dt.date
        treasury.append(frame[[f"{t} Yr" for t in FACTOR_TENORS]])
    usd = pd.concat(treasury).sort_index() / 100.0
    usd.columns = list(FACTOR_TENORS)

    key = "YC/B.U2.EUR.4F.G_N_A.SV_C_YM.BETA0+BETA1+BETA2+BETA3+TAU1+TAU2"
    raw = pd.read_csv(_download(f"ecb/svensson_{start}_{end}.csv", ECB_URL.format(key, start, end), refresh))
    wide = raw.pivot_table(index="TIME_PERIOD", columns="DATA_TYPE_FM", values="OBS_VALUE").dropna()
    parameters = wide[["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]].to_numpy()
    eur = pd.DataFrame([svensson(p, FACTOR_TENORS) / 100.0 for p in parameters], columns=list(FACTOR_TENORS),
                       index=pd.to_datetime(wide.index).date)

    japan = []
    for i, url in enumerate(MOF_URLS):
        frame = pd.read_csv(_download(f"mof/jgb_{i}.csv", url, refresh), skiprows=1, na_values="-",
                            encoding_errors="replace")
        frame.index = pd.to_datetime(frame["Date"], format="%Y/%m/%d", errors="coerce").dt.date
        japan.append(frame.loc[frame.index.notna(), [f"{t}Y" for t in FACTOR_TENORS]].astype(float))
    jpy = pd.concat(japan).sort_index() / 100.0
    jpy = jpy[~jpy.index.duplicated(keep="last")]
    jpy.columns = list(FACTOR_TENORS)

    histories = {"USD": _zeros_from_par(usd), "EUR": eur,
                 "GBP": _boe_zero_curves(_download("boe/oisddata.zip", BOE_URL, refresh)),
                 "JPY": _zeros_from_par(jpy[jpy.index >= start])}
    return {c: h[(h.index >= start) & (h.index <= end)] for c, h in histories.items()}


def fx_history(start: dt.date, end: dt.date, refresh: bool) -> pd.DataFrame:
    """USD per unit of each other currency, by date, from the ECB's rates against the euro."""
    others = "+".join(sorted(c for c in CURRENCIES if c != "EUR"))
    raw = pd.read_csv(_download(f"ecb/fx_{start}_{end}.csv", ECB_URL.format(f"EXR/D.{others}.EUR.SP00.A", start, end),
                                refresh))
    per_euro = raw.pivot_table(index="TIME_PERIOD", columns="CURRENCY", values="OBS_VALUE").dropna()
    per_euro.index = pd.to_datetime(per_euro.index).date
    per_euro["EUR"] = 1.0
    return pd.DataFrame({c: per_euro["USD"] / per_euro[c] for c in CURRENCIES if c != "USD"})


# --- market dynamics ---------------------------------------------------------------------------

def _garch_t_fit(series: List[np.ndarray]) -> Tuple[float, float, float]:
    """One `(alpha, beta, nu)` for all `series` of daily moves by maximum likelihood: GARCH(1,1)
    with Student-t innovations, each series' long-run variance its sample variance. Kept to
    parameters whose moves have a finite kurtosis: the unconstrained fit (persistence 0.996) does
    not, and the volatility of a simulated decade is then anything at all."""
    standardized = [s / s.std() for s in series]

    def negative_log_likelihood(x):
        alpha, beta, nu = x
        if alpha < 0.0 or beta < 0.0 or nu <= 4.1:
            return 1e10
        kurtosis = 3.0 * (nu - 2.0) / (nu - 4.0)
        if kurtosis * alpha ** 2 + 2.0 * alpha * beta + beta ** 2 > MAX_FOURTH_MOMENT_GROWTH:
            return 1e10
        total = 0.0
        for z in standardized:
            drive = (1.0 - alpha - beta) + alpha * np.concatenate([[1.0], z[:-1] ** 2])
            h = signal.lfilter([1.0], [1.0, -beta], drive, zi=[beta])[0]
            total += np.sum(special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2) * h)
                            - (nu + 1) / 2 * np.log1p(z ** 2 / (h * (nu - 2))))
        return -total

    fit = optimize.minimize(negative_log_likelihood, (0.05, 0.92, 8.0), method="Nelder-Mead",
                            options={"maxiter": 2000, "xatol": 1e-5, "fatol": 1e-4})
    return tuple(float(v) for v in fit.x)


def dynamics(histories: Dict[str, pd.DataFrame], fx: pd.DataFrame) -> dict:
    """Factors of the daily moves: `COMPONENTS` principal components per currency, then each log
    FX spot. Each has a daily volatility, and a mean reversion matching the spread of its level
    over the sample (a mean-reverting factor's stationary variance is `daily^2 / (2 speed)`)."""
    common = sorted(set.intersection(*(set(h.index) for h in histories.values()), set(fx.index)))
    loadings, levels, names = {}, [], []
    for ccy in CURRENCIES:
        values = histories[ccy].loc[common].to_numpy()
        moves = values[CORRELATION_DAYS:] - values[:-CORRELATION_DAYS]
        eigenvalues, vectors = np.linalg.eigh(np.cov(moves, rowvar=False))
        top = vectors[:, ::-1][:, :COMPONENTS]
        # Signs fixed: the first component raises every rate, the others raise the long end.
        top = top * np.where(np.r_[top[:, 0].sum(), top[-1, 1:]] < 0, -1.0, 1.0)
        loadings[ccy] = {"tenors": list(FACTOR_TENORS), "loadings": np.round(top.T, 5).tolist(),
                         "explained": round(float(eigenvalues[::-1][:COMPONENTS].sum() / eigenvalues.sum()), 4)}
        levels.append(values @ top)
        names += [f"{ccy}:{k + 1}" for k in range(COMPONENTS)]
    levels.append(np.log(fx.loc[common, [c for c in CURRENCIES if c != "USD"]].to_numpy()))
    names += [f"FX:{c}USD" for c in CURRENCIES if c != "USD"]
    level = np.concatenate(levels, axis=1)
    daily = np.diff(level, axis=0)
    weekly = level[CORRELATION_DAYS:] - level[:-CORRELATION_DAYS]
    daily_vol = daily.std(axis=0)
    speed = daily_vol ** 2 / (2.0 * level.var(axis=0))
    firsts = [names.index(f"{c}:1") for c in CURRENCIES]
    alpha, beta, nu = _garch_t_fit([daily[:, i] for i in firsts])
    ten = FACTOR_TENORS.index(10)
    return {
        "from": str(common[0]), "to": str(common[-1]), "days": len(common), "factors": names, "curves": loadings,
        "daily_volatility": [float(f"{v:.5g}") for v in daily_vol],
        "mean_reversion_per_day": [float(f"{v:.4g}") for v in speed],
        "correlation": np.round(np.corrcoef(weekly, rowvar=False), 4).tolist(),
        "kurtosis": [round(float(k), 1) for k in ((daily - daily.mean(axis=0)) ** 4).mean(axis=0)
                     / daily.var(axis=0) ** 2],
        "garch": {"alpha": round(alpha, 4), "beta": round(beta, 4), "student_t_dof": round(nu, 2)},
        "ten_year_volatility": {c: round(float(np.diff(histories[c].loc[common].to_numpy()[:, ten]).std()
                                               * np.sqrt(252)), 5) for c in CURRENCIES},
    }


# --- swaption volatilities ---------------------------------------------------------------------

def volatilities(ten_year_volatility: Dict[str, float]) -> dict:
    """The mean ATM normal grid of ORE's example dates for USD and EUR; USD's scaled by the ratio
    of realized 10-year rate volatility for the others. `level_sd` and `short_sd` are the spread
    over the dates of the log volatility at five years, and of one month over five years."""
    pattern = re.compile(r"^([\d-]+)[,\s]+SWAPTION/RATE_NVOL/([A-Z]{3})/(?:[A-Z][\w-]*/)?(\d+[MY])/(\d+[MY])/ATM"
                         r"[,\s]+([\d.eE-]+)")
    grids = collections.defaultdict(list)
    for name, (date, currencies) in VOL_FILES.items():
        found = {}
        with open(ROOT / "reference/ORE/Examples" / name, encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                match = pattern.match(line)
                if match and match[1] == date:
                    found[match[2], match[3], match[4]] = float(match[5])
        for ccy in currencies:
            grids[ccy].append([[found[ccy, o, s] for s in SWAP_TENORS] for o in OPTION_TENORS])
    mean = {c: np.mean(g, axis=0) for c, g in grids.items()}
    logs = {c: np.log(np.asarray(g)) for c, g in grids.items()}
    row, column, short = OPTION_TENORS.index("5Y"), SWAP_TENORS.index("5Y"), OPTION_TENORS.index("1M")
    level = [g[:, row, column] - g[:, row, column].mean() for g in logs.values()]
    tilt = [g[:, short, column] - g[:, row, column] for g in logs.values()]
    tilt = [x - x.mean() for x in tilt]
    out = {"option_tenors": list(OPTION_TENORS), "swap_tenors": list(SWAP_TENORS),
           "level_sd": round(float(np.concatenate(level).std(ddof=len(level))), 4),
           "short_sd": round(float(np.concatenate(tilt).std(ddof=len(tilt))), 4), "atm_normal": {}, "from": {}}
    for ccy in CURRENCIES:
        ratio = 1.0 if ccy in mean else ten_year_volatility[ccy] / ten_year_volatility["USD"]
        out["atm_normal"][ccy] = np.round(mean.get(ccy, mean["USD"]) * ratio, 6).tolist()
        out["from"][ccy] = (f"mean of {len(grids[ccy])} ORE example dates" if ccy in mean else
                            f"USD grid x {ratio:.3f}, the ratio of realized 10-year volatility")
    return out


# --- trades ------------------------------------------------------------------------------------

_PRODUCT = re.compile(r"^NA/(Swap|O Opt Epn) (OIS|Fxd Flt) (" + "|".join(CURRENCIES) + ")$")
_MONTHS = {"MNTH": 1, "YEAR": 12}


def _number(column: pd.Series) -> pd.Series:
    return pd.to_numeric(column.str.replace(",", "").str.rstrip("+"), errors="coerce")


def read_trades(paths: List[Path]) -> pd.DataFrame:
    """The new swaps and European swaptions of DTCC cumulative reports: not cancelled or
    terminated later in them, without an embedded option, starting no earlier than traded (a
    backdated start is an old trade reported again)."""
    frames = []
    for path in paths:
        with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as handle:
            frames.append(pd.read_csv(handle, dtype=str, keep_default_na=False))
    raw = pd.concat(frames, ignore_index=True)
    withdrawn = set(raw.loc[raw["Action type"].isin(("EROR", "TERM")), "Original Dissemination Identifier"])
    product = raw["UPI FISN"].str.strip().str.extract(_PRODUCT)
    keep = ((raw["Action type"] == "NEWT") & (raw["Event type"] == "TRAD") & product[0].notna()
            & (raw["Embedded Option type"] == "") & ~raw["Dissemination Identifier"].isin(withdrawn))
    raw, product = raw[keep], product[keep]
    option = product[0] != "Swap"
    fixed = pd.concat([_number(raw[f"Fixed rate-Leg {n}"]) for n in (1, 2)], axis=1)
    fixed.columns = [1, 2]
    floating_leg = np.where(fixed[1].notna(), 2, 1)
    months = []
    for n in (1, 2):
        count = pd.to_numeric(raw[f"Floating rate reset frequency period multiplier-leg {n}"], errors="coerce")
        months.append(raw[f"Floating rate reset frequency period-leg {n}"].map(_MONTHS) * count)
    expiration = pd.to_datetime(raw["Expiration Date"], errors="coerce")
    underlying_end = pd.to_datetime(raw["Maturity date of the underlier"], errors="coerce")
    strike = _number(raw["Strike Price"])
    trades = pd.DataFrame({
        "option": option, "kind": product[1].map({"OIS": "OIS", "Fxd Flt": "Fixed-Float"}), "currency": product[2],
        "notional": _number(raw["Notional amount-Leg 1"]),
        "rate": strike.where(option & strike.notna(), fixed[1].fillna(fixed[2])),
        "traded": pd.to_datetime(raw["Execution Timestamp"].str[:10], errors="coerce"),
        "start": pd.to_datetime(raw["Effective Date"], errors="coerce").where(~option, expiration),
        "end": expiration.where(~option, underlying_end),
        "index_months": np.where(floating_leg == 2, months[1], months[0]),
    }).dropna(subset=["notional", "rate", "traded", "start", "end"])
    trades["length"] = (trades["end"] - trades["start"]).dt.days / 365.25
    trades["lag_days"] = (trades["start"] - trades["traded"]).dt.days
    return trades[(trades["notional"] > 0) & (trades["rate"].abs() < 0.5) & (trades["length"] > 0)
                  & (trades["lag_days"] >= 0)]


def par_quotes(swaps: pd.DataFrame, min_trades: int = 3) -> Dict[float, float]:
    """`{years: median rate}` of the swaps starting within a week of their trade date."""
    spot = swaps[swaps["lag_days"] <= 7]
    quotes = {}
    for tenor in QUOTE_TENORS:
        near = spot.loc[(spot["length"] - tenor).abs() <= (7 if tenor < 1 else 15) / 365.25, "rate"]
        if len(near) >= min_trades:
            quotes[float(tenor)] = float(near.median())
    return quotes


def anchor_curves(trades: pd.DataFrame, day: pd.Timestamp) -> dict:
    """Svensson curves on `day`: the overnight discount curve per currency, and the forwarding
    curve of each Ibor index tenor with enough quotes. An index without a curve reads the
    overnight curve (the generic 12-month index stands in for compounded overnight)."""
    swaps = trades[~trades["option"] & (trades["traded"] == day)]
    out = {}
    for ccy in CURRENCIES:
        own = swaps[swaps["currency"] == ccy]
        quotes = par_quotes(own[own["kind"] == "OIS"])
        curve = bootstrap(quotes)
        times = sorted(quotes)
        parameters = fit_svensson(times, np.interp(times, curve.times, curve.rates))
        error = svensson(parameters, times) - np.interp(times, curve.times, curve.rates)
        out[ccy] = {"discount": [round(p, 8) for p in parameters], "index": {}, "quoted_tenors": len(quotes),
                    "fit_rms_bp": round(float(np.sqrt(np.mean(error ** 2)) * 1e4), 2)}
        # Only an Ibor has a basis; USD's and GBP's fixed-float swaps reference term overnight rates.
        for months in (3, 6) if ccy in ("EUR", "JPY") else ():
            ibor = par_quotes(own[(own["kind"] == "Fixed-Float") & (own["index_months"] == months)])
            if len(ibor) >= 6:
                grid = np.arange(0.0, 41.0)
                smooth = Curve(tuple(grid), tuple(svensson(parameters, grid)))
                forward = bootstrap(ibor, smooth)
                at = sorted(ibor)
                out[ccy]["index"][str(months)] = [round(p, 8) for p in fit_svensson(
                    at, np.interp(at, forward.times, forward.rates))]
    return out


def _quantiles(values) -> List[float]:
    return [float(f"{q:.4g}") for q in np.quantile(np.asarray(values, dtype=float), QUANTILES)]


def swap_profile(trades: pd.DataFrame, spots: Dict[str, float]) -> dict:
    """Per currency and kind: the share of new swaps in each length bucket, and per bucket the
    lengths traded (months), the size quantiles (USD) and the share and lag quantiles (days) of
    forward starts. A bucket with few trades reads the same kind's over all currencies."""
    swaps = trades[~trades["option"] & (trades["length"] < LENGTHS[-1])].copy()
    swaps["usd"] = swaps["notional"] * swaps["currency"].map(spots)
    swaps["bucket"] = pd.cut(swaps["length"], LENGTHS, labels=False)
    months = np.maximum(1, np.round(swaps["length"] * 12))
    swaps["months"] = np.where(months > 24, 12 * np.round(months / 12), months).astype(int)

    def describe(group):
        counts = group["months"].value_counts(normalize=True)
        counts = counts[counts >= 0.01]
        forward = group.loc[group["lag_days"] > 7, "lag_days"]
        return {"months": {str(m): round(float(s / counts.sum()), 4) for m, s in counts.items()},
                "usd_notional": _quantiles(group["usd"]), "forward_share": round(len(forward) / len(group), 4),
                "forward_days": _quantiles(forward) if len(forward) >= 20 else None}

    out = {"buckets_years": list(LENGTHS), "quantiles": list(QUANTILES), "cells": {}}
    for kind in ("OIS", "Fixed-Float"):
        pooled = swaps[swaps["kind"] == kind]
        pool = {b: describe(g) for b, g in pooled.groupby("bucket")}
        for ccy in CURRENCIES:
            own = pooled[pooled["currency"] == ccy]
            shares = own["bucket"].value_counts(normalize=True)
            cell = {"trades": len(own), "buckets": {}}
            for b, share in sorted(shares.items()):
                group = own[own["bucket"] == b]
                cell["buckets"][str(b)] = {"share": round(float(share), 4),
                                           **(describe(group) if len(group) >= MIN_TRADES else pool[b])}
            if kind == "Fixed-Float":
                index = own["index_months"].where(own["index_months"].isin((1, 3, 6, 12)), 12.0).value_counts(
                    normalize=True)
                index = index[index >= MIN_INDEX_SHARE]
                cell["index_months"] = {str(int(m)): round(float(s / index.sum()), 4) for m, s in index.items()}
            else:
                cell["index_months"] = {"12": 1.0}
            out["cells"][f"{kind}:{ccy}"] = cell
    return out


def swaption_profile(trades: pd.DataFrame, spots: Dict[str, float]) -> dict:
    """New European swaptions over the four currencies together: the joint share of expiry and
    underlying buckets, size quantiles (USD) per underlying bucket, the strike's distance from
    the forward swap rate on the day's curve, and the index per currency. (How an option settles is
    left blank in the reports.)"""
    options = trades[trades["option"]].copy()
    options["usd"] = options["notional"] * options["currency"].map(spots)
    options["expiry"] = options["lag_days"] / 365.25
    e, u = pd.cut(options["expiry"], EXPIRIES, labels=False), pd.cut(options["length"], UNDERLYINGS, labels=False)
    kept = e.notna() & u.notna()
    options, e, u = options[kept], e[kept].astype(int), u[kept].astype(int)
    joint = np.zeros((len(EXPIRIES) - 1, len(UNDERLYINGS) - 1))
    np.add.at(joint, (e.to_numpy(), u.to_numpy()), 1.0)

    moneyness, curves = [], {}
    swaps = trades[~trades["option"]]
    for row in options.itertuples():
        key = (row.traded, row.currency)
        if key not in curves:
            own = swaps[(swaps["traded"] == row.traded) & (swaps["currency"] == row.currency)]
            discount = par_quotes(own[own["kind"] == "OIS"])
            ibor = par_quotes(own[(own["kind"] == "Fixed-Float") & (own["index_months"] == 6)])
            ready = len(discount) >= 8 and max(discount) >= 20
            curves[key] = None
            if ready:
                d = bootstrap(discount)
                curves[key] = (d, bootstrap(ibor, d) if row.kind == "Fixed-Float" and len(ibor) >= 8 else d)
        if curves[key] is not None:
            moneyness.append(row.rate - par_rate(*curves[key], row.expiry, row.expiry + row.length))
    by_currency = options.groupby("currency")["kind"].value_counts(normalize=True).unstack(fill_value=0.0)
    years = options["length"].round().astype(int)
    lengths = [years[u == b].value_counts(normalize=True) for b in range(len(UNDERLYINGS) - 1)]
    return {
        "trades": len(options), "quantiles": list(QUANTILES), "expiry_buckets_years": list(EXPIRIES),
        "underlying_buckets_years": list(UNDERLYINGS), "joint_share": np.round(joint / joint.sum(), 4).tolist(),
        "usd_notional": [_quantiles(options.loc[u == b, "usd"]) for b in range(len(UNDERLYINGS) - 1)],
        "moneyness": _quantiles(moneyness), "moneyness_trades": len(moneyness),
        "underlying_years": [{str(y): round(float(s), 4) for y, s in shares.items()} for shares in lengths],
        # The underlying's index: an Ibor only where most of the currency's swaptions have one.
        "index_months": {c: 6 if c == "EUR" and by_currency.loc[c].get("Fixed-Float", 0.0) > 0.5 else 12
                         for c in CURRENCIES},
    }


# --- the CFTC's totals -------------------------------------------------------------------------

def outstanding(page: str) -> dict:
    """Gross notional outstanding (USD) by product and currency, and by product and tenor
    (months), of a Weekly Swaps Report interest-rate page."""
    text = re.sub(r"<(script|style).*?</\1>", " ", page, flags=re.S)
    text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).replace("\xa0", " ")
    date = re.search(r"Interest Rate \(Millions of USD\) - (\d\d)/(\d\d)/(\d{4})", text)

    def table(title: str, columns: List[str]) -> Dict[str, Dict[str, float]]:
        section = text[text.index(title):]
        out = {}
        for product in ("OIS", "Fixed-Float", "Swaption"):
            numbers = re.search(re.escape(product) + r"((?: [\d,]+)+)", section)[1].split()
            out[product] = {c: float(n.replace(",", "")) * 1e6 for c, n in zip(columns, numbers)}
        return out

    by_currency = table("IRS by Product & Major Currency", ["USD", "EUR", "GBP", "JPY"])
    return {"report_date": f"{date[3]}-{date[1]}-{date[2]}", "by_currency": by_currency,
            "by_tenor_months": table("IRS by Product & Tenor", ["0-3", "3-6", "6-12", "12-24", "24-60", "60+"])}


# --- the reference file ------------------------------------------------------------------------

def calibrate(end: dt.date, weekdays: int = 22, years: int = 11, refresh: bool = False) -> dict:
    """The reference: trades of the `weekdays` ending on `end`, curves of that day, and market
    moves over `years`."""
    days, day = [], end
    while len(days) < weekdays:
        if day.weekday() < 5:
            days.append(day)
        day -= dt.timedelta(days=1)
    reports = [_download(f"dtcc/{d}.zip", DTCC_URL.format(d), refresh) for d in sorted(days)]
    trades = read_trades([p for p in reports if p is not None])
    start = end.replace(year=end.year - years)
    fx = fx_history(start, end, refresh)
    spots = {"USD": 1.0, **{c: float(fx[c].iloc[-1]) for c in fx}}
    moves = dynamics(curve_histories(start, end, refresh), fx)
    cftc = _download(f"cftc/rates_{dt.date.today()}.html", CFTC_URL, refresh)
    return {
        "asof": str(end), "trades_from": str(min(days)), "currencies": list(CURRENCIES),
        "fx_spots": {f"{c}USD": float(f"{s:.6g}") for c, s in spots.items() if c != "USD"},
        "curves": anchor_curves(trades, pd.Timestamp(end)), "dynamics": moves,
        "swaption_volatility": volatilities(moves.pop("ten_year_volatility")),
        "outstanding": outstanding(cftc.read_text(encoding="utf-8")),
        "swaps": swap_profile(trades, spots), "swaptions": swaption_profile(trades, spots),
    }


def write(reference: dict) -> None:
    text = json.dumps(reference, indent=1)
    # Lists of numbers on one line: the file is read in diffs.
    text = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m[1]) + "]", text)
    REFERENCE_PATH.write_text(text + "\n", encoding="utf-8")
    print(f"{REFERENCE_PATH} ({len(text) / 1e3:.0f} kB)")
