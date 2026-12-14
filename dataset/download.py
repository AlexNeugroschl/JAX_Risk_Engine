"""
Downloads, each kept in `dataset/data/raw/` as published, and fetched again only on request.

  * DTCC Public Price Dissemination, CFTC cumulative slice reports: one zipped CSV per asset
    class per day, every trade publicly disseminated that day (UTC) under CFTC Part 43.
  * The CFTC Weekly Swaps Report's interest-rate table (gross notional outstanding by product,
    currency and tenor): one HTML page, the latest week only.
  * ECB euro foreign exchange reference rates (FX spots).

The sources are public, but their terms of use are their owners'; nothing downloaded here is
committed (`dataset/data/` is gitignored), so check them before publishing a dataset.
"""
import datetime as dt
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from dataset import RAW_DIR

DTCC_CUMULATIVE_URL = "https://pddata.dtcc.com/ppd/api/report/cumulative/cftc/CFTC_CUMULATIVE_{asset}_{date}.zip"
WSR_RATES_URL = "https://www.cftc.gov/MarketReports/SwapsReports/L2IRSGrossExp.html"
ECB_EXR_URL = ("https://data-api.ecb.europa.eu/service/data/EXR/D.{currencies}.EUR.SP00.A"
               "?startPeriod={start}&endPeriod={end}&format=csvdata")

#: A generic client name: nothing about the user goes to the sources.
USER_AGENT = "Mozilla/5.0 (compatible; jax-risk-engine-dataset/0.1)"
TIMEOUT_SECONDS = 120


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return response.read()


def _save(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_bytes(payload)
    partial.replace(path)
    return path


def dates(start: dt.date, end: dt.date) -> List[dt.date]:
    """The weekdays from `start` to `end`, both included: the days a repository publishes trades."""
    days = (end - start).days
    return [d for d in (start + dt.timedelta(n) for n in range(days + 1)) if d.weekday() < 5]


def ddr_path(day: dt.date, asset: str = "RATES") -> Path:
    return RAW_DIR / "ddr" / f"CFTC_CUMULATIVE_{asset}_{day:%Y_%m_%d}.zip"


def download_ddr(days: Iterable[dt.date], asset: str = "RATES", refresh: bool = False,
                 log=print) -> List[Path]:
    """The cumulative report of each day, downloaded unless already there (`refresh` fetches it
    again). A day with no report (a holiday, or not yet published) is reported and skipped."""
    paths = []
    for day in days:
        path = ddr_path(day, asset)
        if path.exists() and not refresh:
            paths.append(path)
            continue
        url = DTCC_CUMULATIVE_URL.format(asset=asset, date=f"{day:%Y_%m_%d}")
        try:
            payload = _fetch(url)
        except urllib.error.HTTPError as exc:
            log(f"{day}: no {asset} report ({exc.code})")
            continue
        if not payload.startswith(b"PK"):
            log(f"{day}: the {asset} report is not a zip file ({len(payload)} bytes); skipped")
            continue
        paths.append(_save(path, payload))
        log(f"{day}: {path.name} ({len(payload) / 1e6:.1f} MB)")
    return paths


def wsr_path(fetched_on: dt.date) -> Path:
    return RAW_DIR / "wsr" / f"L2IRSGrossExp_{fetched_on:%Y_%m_%d}.html"


def download_wsr(refresh: bool = False, log=print) -> Path:
    """The Weekly Swaps Report's interest-rate table, as published today (the page carries the
    report's own date, which `dataset.wsr` reads)."""
    path = wsr_path(dt.date.today())
    if path.exists() and not refresh:
        return path
    payload = _fetch(WSR_RATES_URL)
    log(f"{path.name} ({len(payload) / 1e3:.0f} kB)")
    return _save(path, payload)


def ecb_path(start: dt.date, end: dt.date) -> Path:
    return RAW_DIR / "ecb" / f"EXR_{start:%Y_%m_%d}_{end:%Y_%m_%d}.csv"


def download_ecb_fx(currencies: Sequence[str], start: dt.date, end: dt.date, refresh: bool = False,
                    log=print) -> Optional[Path]:
    """ECB reference rates (units of each currency per euro) from `start` to `end`."""
    others = sorted({c for c in currencies if c != "EUR"} | {"USD"})
    path = ecb_path(start, end)
    if path.exists() and not refresh:
        return path
    url = ECB_EXR_URL.format(currencies="+".join(others), start=f"{start:%Y-%m-%d}", end=f"{end:%Y-%m-%d}")
    try:
        payload = _fetch(url)
    except urllib.error.HTTPError as exc:
        log(f"ECB reference rates {start}..{end}: none ({exc.code})")
        return None
    log(f"{path.name} ({len(payload) / 1e3:.0f} kB)")
    return _save(path, payload)
