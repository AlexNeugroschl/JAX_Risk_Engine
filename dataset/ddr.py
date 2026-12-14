"""
DTCC's CFTC cumulative rates reports, cleaned to one row per trade the engine can price.

The reports follow the CFTC's harmonized Part 43 fields (in force since December 2022): one row
per public dissemination, so a day's file carries new trades and also lifecycle events
(modifications, corrections, terminations, error cancellations) of trades executed earlier.
Counterparties and the direction of a trade (who pays fixed, who bought the option) are never
published.

`clean` keeps the new trades (action `NEWT`, event `TRAD`) of the products the engine prices
and drops the rest with a reason:

  * `NA/Swap OIS <CCY>` and `NA/Swap Fxd Flt <CCY>`: fixed-vs-floating swaps (`swap`);
  * `NA/O Opt Epn OIS <CCY>` and `NA/O Opt Epn Fxd Flt <CCY>`: European swaptions
    (`european_swaption`);
  * everything else (basis swaps, FRAs, caps and floors, cross-currency, inflation, other
    options) is dropped, as is a swap with an embedded option (a cancellable swap, whose
    exercise schedule is not published), and a trade a later error cancellation (`EROR`) or
    termination (`TERM`) in the same files names.

What the cleaned table keeps is as published, with three exceptions the build reports
(`dataset.portfolio`): a notional above the repository's cap is published as the cap with a
"+" (`notional_capped`), the floating index is reduced to its reset tenor in months
(`index_tenor_months`; compounded overnight indices to 12), and the published day count is kept
in `day_count_code` (the engine accrues ACT/365 or ACT/ACT (ICMA) only).
"""
import collections
import json
import re
import zipfile
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from dataset import CLEAN_DIR

#: The cleaned table's columns, in order.
COLUMNS = (
    "dissemination_id", "execution_date", "product", "style", "currency", "notional", "notional_capped",
    "fixed_rate", "effective_date", "maturity_date", "exercise_date", "index_tenor_months", "underlier",
    "premium", "premium_currency", "cleared", "package", "day_count_code", "source",
)

#: The reset tenors the engine's generic index is built at (`<CCY>-SIMINDEX-<n>M`).
INDEX_TENORS_MONTHS = (1, 3, 6, 12)
#: A floating leg's tenor when the report gives none, by currency (the market's usual Ibor tenor).
DEFAULT_IBOR_TENOR_MONTHS = {"EUR": 6, "GBP": 6, "JPY": 6, "CHF": 6, "AUD": 6, "SEK": 3, "NOK": 6, "PLN": 6}

#: A fixed rate or strike outside this range (as a decimal) is a reporting error or a unit mix.
MAX_ABS_RATE = 0.5

_FISN = re.compile(r"^NA/(?P<kind>Swap|O Opt (?P<style>\w+)) (?P<leg>OIS|Fxd Flt) (?P<ccy>[A-Z]{3})$")


def read_report(path: Path) -> pd.DataFrame:
    """One cumulative report (the zip as downloaded, or its CSV), every field a string."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
            if len(names) != 1:
                raise ValueError(f"{path.name}: expected one CSV in the archive, found {names}")
            with archive.open(names[0]) as handle:
                frame = pd.read_csv(handle, dtype=str, keep_default_na=False)
    else:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame["source"] = path.name
    return frame


def parse_amount(value: str) -> Tuple[float, bool]:
    """A published amount, `"783,392,701+"` -> `(783392701.0, True)`: the "+" marks a
    notional above the repository's public dissemination cap. Blank or malformed is NaN."""
    text = value.strip().replace(",", "")
    capped = text.endswith("+")
    try:
        return float(text.rstrip("+")), capped
    except ValueError:
        return float("nan"), capped


def _rate(value: str) -> float:
    try:
        return float(value) if value.strip() else float("nan")
    except ValueError:
        return float("nan")


def _months(period: str, multiplier: str) -> Optional[int]:
    """A frequency field pair (`MNTH`, `3`) in months, or None for daily, weekly, term or blank."""
    try:
        count = int(float(multiplier)) if multiplier.strip() else 1
    except ValueError:
        return None
    if count <= 0:
        return None
    return {"MNTH": count, "YEAR": 12 * count}.get(period.strip())


def _snap_tenor(months: int) -> int:
    return min(INDEX_TENORS_MONTHS, key=lambda t: (abs(t - months), t))


def _index_tenor(row: pd.Series, style: str, floating_leg: int, currency: str) -> int:
    """The engine index's reset tenor for this trade: 12 months for an overnight index swap
    (compounded overnight, paid annually, which the engine's generic index stands in for), else
    the floating leg's reset or payment frequency, snapped to `INDEX_TENORS_MONTHS`."""
    if style == "OIS":
        return 12
    n = floating_leg
    for period, multiplier in ((f"Floating rate reset frequency period-leg {n}",
                                f"Floating rate reset frequency period multiplier-leg {n}"),
                               (f"Floating rate payment frequency period-Leg {n}",
                                f"Floating rate payment frequency period multiplier-Leg {n}")):
        months = _months(row.get(period, ""), row.get(multiplier, ""))
        if months:
            return _snap_tenor(months)
    return DEFAULT_IBOR_TENOR_MONTHS.get(currency, 3)


def _withdrawn(frame: pd.DataFrame) -> set:
    """Dissemination ids that an error cancellation or a termination in these files names."""
    later = frame[frame["Action type"].isin(("EROR", "TERM"))]
    return set(later["Original Dissemination Identifier"]) | set(later.loc[later["Action type"] == "EROR",
                                                                            "Dissemination Identifier"])


def _date(value: str):
    value = value.strip()
    return value if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) else None


def clean(frame: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """The new trades of `frame` the engine prices, as `COLUMNS`, and the count of every other
    row by the reason it was dropped. `frame` may hold several days' reports."""
    dropped = collections.Counter()
    withdrawn = _withdrawn(frame)
    rows = []
    for _, row in frame.iterrows():
        if row["Action type"] != "NEWT":
            dropped[f"lifecycle event ({row['Action type']})"] += 1
            continue
        if row["Event type"] != "TRAD":
            dropped[f"new trade from an event ({row['Event type'] or 'blank'})"] += 1
            continue
        if row["Dissemination Identifier"] in withdrawn:
            dropped["cancelled or terminated later in these files"] += 1
            continue
        match = _FISN.match(row["UPI FISN"].strip())
        if match is None:
            dropped["product not priced"] += 1
            continue
        option = match["kind"] != "Swap"
        if option and match["style"] != "Epn":
            dropped[f"option style not priced ({match['style']})"] += 1
            continue
        if row["Embedded Option type"].strip():
            dropped["embedded option (exercise schedule not published)"] += 1
            continue
        style = "OIS" if match["leg"] == "OIS" else "FxdFlt"
        currency = match["ccy"]
        notional, capped = parse_amount(row["Notional amount-Leg 1"])
        if not np.isfinite(notional) or notional <= 0.0:
            dropped["no positive notional"] += 1
            continue
        fixed = [_rate(row["Fixed rate-Leg 1"]), _rate(row["Fixed rate-Leg 2"])]
        if option:
            strike = _rate(row["Strike Price"])
            rate = strike if np.isfinite(strike) else fixed[0]
            floating_leg = 2
        else:
            legs = [i for i, r in enumerate(fixed) if np.isfinite(r)]
            if len(legs) != 1:
                dropped["not one fixed leg"] += 1
                continue
            rate, floating_leg = fixed[legs[0]], 2 - legs[0]
        if not (np.isfinite(rate) and abs(rate) < MAX_ABS_RATE):
            dropped["fixed rate missing or out of range"] += 1
            continue
        effective, expiration = _date(row["Effective Date"]), _date(row["Expiration Date"])
        if option:
            exercise, maturity = expiration, _date(row["Maturity date of the underlier"])
        else:
            exercise, maturity = None, expiration
        if effective is None or maturity is None or (option and exercise is None):
            dropped["dates missing"] += 1
            continue
        if maturity <= (exercise if option else effective):
            dropped["dates out of order"] += 1
            continue
        premium, _ = parse_amount(row["Option Premium Amount"]) if option else (float("nan"), False)
        fixed_leg = 3 - floating_leg
        rows.append({
            "dissemination_id": row["Dissemination Identifier"],
            "execution_date": row["Execution Timestamp"][:10],
            "product": "european_swaption" if option else "swap",
            "style": style,
            "currency": currency,
            "notional": notional,
            "notional_capped": capped,
            "fixed_rate": rate,
            "effective_date": effective,
            "maturity_date": maturity,
            "exercise_date": exercise,
            "index_tenor_months": _index_tenor(row, style, floating_leg, currency),
            "underlier": row["UPI Underlier Name"].strip(),
            "premium": premium,
            "premium_currency": row["Option Premium Currency"].strip() if option else "",
            "cleared": row["Cleared"].strip() in ("Y", "I"),
            "package": row["Package indicator"].strip().upper() == "TRUE",
            "day_count_code": row[f"Fixed rate day count convention-leg {fixed_leg}"].strip(),
            "source": row["source"],
        })
    cleaned = pd.DataFrame(rows, columns=list(COLUMNS))
    cleaned = cleaned.drop_duplicates("dissemination_id", keep="first")
    return cleaned, dict(sorted(dropped.items(), key=lambda kv: -kv[1]))


def clean_path(name: str) -> Path:
    return CLEAN_DIR / f"{name}.csv.gz"


def clean_reports(paths: Sequence[Path], name: str, log=print) -> Path:
    """Clean `paths` together (so a later day's cancellation removes an earlier day's trade)
    into `dataset/data/clean/<name>.csv.gz`, with the drop counts beside it in
    `<name>.report.json`."""
    if not paths:
        raise ValueError("no reports to clean")
    frame = pd.concat([read_report(p) for p in paths], ignore_index=True)
    cleaned, dropped = clean(frame)
    path = clean_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(path, index=False)
    report = {"sources": [Path(p).name for p in paths], "rows": len(frame), "kept": len(cleaned),
              "kept_by_product": cleaned["product"].value_counts().to_dict(),
              "kept_by_currency": cleaned["currency"].value_counts().to_dict(), "dropped": dropped}
    path.with_name(f"{name}.report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"{path.name}: kept {len(cleaned)} of {len(frame)} rows")
    return path


def load_clean(paths: Iterable[Path]) -> pd.DataFrame:
    """Cleaned tables, concatenated (a trade in two of them kept once). A swap's exercise date
    and premium currency read as empty strings, a missing premium as NaN."""
    frames = [pd.read_csv(p, dtype={"dissemination_id": str, "exercise_date": str, "premium_currency": str,
                                    "day_count_code": str, "underlier": str},
                          keep_default_na=False, na_values={"premium": [""], "fixed_rate": [""]})
              for p in paths]
    frame = pd.concat(frames, ignore_index=True).drop_duplicates("dissemination_id", keep="first")
    return frame.reset_index(drop=True)
