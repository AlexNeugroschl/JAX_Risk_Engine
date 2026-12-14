"""
The CFTC Weekly Swaps Report's interest-rate table: gross notional outstanding (USD millions) by
product and currency and by product and tenor, the mix `dataset.synthetic` draws portfolios
from.

The report holds no trades, only these totals, over every swap dealer's book reported to a US
swap data repository (cleared swaps counted once). `parse` reads the page as published
(`dataset.download.download_wsr`) with the standard library's HTML parser; `DEFAULT_MIX` is the
report of 2026-11-20, so a synthetic portfolio needs no download.
"""
import html.parser
import json
import re
from pathlib import Path
from typing import Dict, List

#: The tenor buckets of the report, in months (the last open-ended).
TENOR_BUCKETS = ("0-3", "3-6", "6-12", "12-24", "24-60", "60+")

DEFAULT_MIX = {
    "report_date": "2026-11-20",
    "source": "https://www.cftc.gov/MarketReports/SwapsReports/L2IRSGrossExp.html",
    "unit": "USD millions, gross notional outstanding",
    "by_currency": {
        "Basis": {"USD": 7506620, "EUR": 2533936, "GBP": 58513, "JPY": 59539, "AUD": 3917754, "Other": 338236},
        "Fixed-Float": {"USD": 2056628, "EUR": 63855910, "GBP": 66997, "JPY": 3355965, "AUD": 14639145,
                        "Other": 24498290},
        "OIS": {"USD": 103093000, "EUR": 43444616, "GBP": 31472484, "JPY": 14976740, "AUD": 8073445,
                "Other": 35721986},
        "Swaption": {"USD": 15538383, "EUR": 9050527, "GBP": 2526402, "JPY": 1491853, "AUD": 294456,
                     "Other": 338511},
        "OTHER": {"USD": 11727461, "EUR": 40199961, "GBP": 3617328, "JPY": 90746, "AUD": 39527,
                  "Other": 3848004},
    },
    "by_tenor": {
        "Basis": {"0-3": 3994572, "3-6": 597020, "6-12": 2130232, "12-24": 1615243, "24-60": 2474899,
                  "60+": 3602631},
        "Fixed-Float": {"0-3": 10000217, "3-6": 5701517, "6-12": 12386895, "12-24": 15745953, "24-60": 28255508,
                        "60+": 36382846},
        "OIS": {"0-3": 83439405, "3-6": 6631372, "6-12": 24823500, "12-24": 26885426, "24-60": 44534978,
                "60+": 50467591},
        "Swaption": {"0-3": 2849709, "3-6": 2619483, "6-12": 6983912, "12-24": 6221069, "24-60": 5353145,
                     "60+": 5212814},
        "OTHER": {"0-3": 35866884, "3-6": 639970, "6-12": 5927305, "12-24": 3758898, "24-60": 6112086,
                  "60+": 7217884},
    },
}


class _Tables(html.parser.HTMLParser):
    """Every <table> of a page as rows of cell texts (footnote markers in <sup> dropped)."""

    def __init__(self):
        super().__init__()
        self.tables: List[List[List[str]]] = []
        self._row = None
        self._cell = None
        self._sup = 0

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
        elif tag == "sup":
            self._sup += 1

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if any(self._row):
                self.tables[-1].append(self._row)
            self._row = None
        elif tag == "sup":
            self._sup = max(0, self._sup - 1)

    def handle_data(self, data):
        if self._cell is not None and not self._sup:
            self._cell.append(data)


def _number(text: str) -> float:
    return float(text.replace(",", "").strip() or "nan")


def _label(text: str) -> str:
    """A header or row label without a trailing footnote number ("USD 3" -> "USD", "OTHER*" -> "OTHER")."""
    return re.sub(r"\s+\d+$", "", text).rstrip("*").strip()


def _section(rows: List[List[str]], columns: List[str]) -> Dict[str, Dict[str, float]]:
    """The block of `rows` whose header row has exactly `columns` after "Product", as
    `{product: {column: value}}`, its TOTAL row left out."""
    for i, row in enumerate(rows):
        labels = [_label(c) for c in row]
        if labels and labels[0] == "Product" and [c for c in labels[1:] if c != "Total"] == columns:
            out = {}
            for body in rows[i + 1:]:
                name = _label(body[0])
                if name == "TOTAL" or not name:
                    break
                values = [_number(c) for c in body[1:1 + len(columns)]]
                out[name] = dict(zip(columns, values))
            return out
    raise ValueError(f"no table with the columns {columns}")


def parse(page: str) -> dict:
    """The mix (as `DEFAULT_MIX`) of a Weekly Swaps Report interest-rate page."""
    tables = _Tables()
    tables.feed(page)
    rows = [row for table in tables.tables for row in table]
    title = re.search(r"Interest Rate \(Millions of USD\) - (\d{2})/(\d{2})/(\d{4})", page)
    currency_columns = None
    for row in rows:
        labels = [_label(c) for c in row]
        if labels and labels[0] == "Product" and "USD" in labels and "Other" in labels:
            currency_columns = [c for c in labels[1:] if c != "Total"]
            break
    if currency_columns is None:
        raise ValueError("no product-by-currency table")
    return {
        "report_date": f"{title[3]}-{title[1]}-{title[2]}" if title else None,
        "source": "CFTC Weekly Swaps Report, Gross Notional Outstanding - Interest Rate",
        "unit": "USD millions, gross notional outstanding",
        "by_currency": _section(rows, currency_columns),
        "by_tenor": _section(rows, list(TENOR_BUCKETS)),
    }


def load(path: Path) -> dict:
    """A mix from a saved page (.html) or a mix written as JSON."""
    text = Path(path).read_text(encoding="utf-8")
    return json.loads(text) if Path(path).suffix == ".json" else parse(text)
