"""
How a comparison reads two runs' results against each other (decision A-31; the call is
`engine.api.comparisons`): each result's figures by name (`figures`), and one run's against an
oracle's, figure by figure (`compare`). Pure arithmetic on result documents: no queue, no HTTP.

**Figures** (`figures`): what a result carries, by name, wherever two results both have it.

    npv, trades/<id>/npv                              today's values
    market_risk/<VaR_99|ES_97.5|...>                  VaR and ES
    market_risk/base_npv, market_risk/trades/<id>/base_npv
    market_risk/pnl [scenario, trade], market_risk/portfolio_pnl [scenario]
    exposure/netting_set/<figure>, exposure/trades/<id>/<figure>
                                                      epe, ene, ee_b, eee_b, epe_b, eepe_b, PFE_<q>
    exposure/npv_cube [path, date, trade]
    trades/<id>/greeks/<greek>                        the Greeks, flattened
    calibration/<ccy>/sigma                           a calibrated model's volatility

A profile's `times` are not a figure: ORE's are its own day count's.

**Readings** (`compare`), by whether the two runs saw the same random numbers:

  - *exact*: the same scenarios or paths (every figure of two runs of one engine; every figure
    but exposure's of two engines, market risk's scenarios being the request's). The largest
    absolute difference passes within `atol + rtol * max |oracle|`.
  - *sampling*: exposure's figures when the two runs are different engines, each drawing paths
    of its own (decision X-1). The difference at each date over the combined Monte Carlo standard
    error passes within `sampling_sigmas`. EPE and ENE carry their standard errors in the
    engine's results (`ExposureProfile.epe_standard_error`); ORE reports none, and a run of ORE's
    is taken to have the engine's at the same path count (one model, one sample size), so the
    combined error is the engine's times sqrt(2). A figure without a standard error on either
    side is *unjudged*, with the reason.

A NaN where the other run has a number fails; NaN in both (an empty tail's expected shortfall)
agrees. Market risk also gets the P&L attribution test between the two portfolio P&Ls
(`attribution`): Spearman's rank correlation and the Kolmogorov-Smirnov statistic, green within
decision A-11's thresholds (`compliance/precision-acceptance.json`).
"""
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional

import numpy as np

#: Where decision A-11's thresholds are kept, every one with its citation.
ACCEPTANCE = Path(__file__).resolve().parents[2] / "compliance" / "precision-acceptance.json"
#: The VaR and ES figures of a market-risk result (not their tail counts or standard errors).
_RISK_FIGURE = re.compile(r"^(VaR|ES)_[0-9.]+$")
#: A profile's figures besides PFE (`ExposureProfileSchema`), and those with a standard error.
PROFILE_FIGURES = ("epe", "ene", "ee_b", "eee_b", "epe_b", "eepe_b")
_WITH_ERRORS = ("epe", "ene")
#: The large arrays a result may carry by reference, by figure name: where they sit in it.
ARRAYS = {"market_risk/pnl": ("market_risk", "pnl"), "exposure/npv_cube": ("exposure", "npv_cube")}
EXACT, SAMPLING, UNJUDGED = "exact", "sampling", "unjudged"


@dataclass(frozen=True)
class Figure:
    """One figure of a result: its values, whether they were drawn from the run's own random
    paths (`drawn`), and their Monte Carlo standard error if the result carries one."""
    values: np.ndarray
    drawn: bool = False
    standard_error: Optional[np.ndarray] = None


@dataclass(frozen=True)
class Tolerance:
    """The comparison's tolerances: an exact reading's `rtol` and `atol`, a sampling reading's
    `sampling_sigmas`."""
    rtol: float = 1e-4
    atol: float = 1e-8
    sampling_sigmas: float = 4.0


@dataclass(frozen=True)
class FigureComparison:
    """One figure of a run against an oracle's: its reading, the largest absolute difference and
    its share of the oracle's largest value, for a sampling reading the largest difference in
    standard errors, whether it passes (None when unjudged) and why not judged."""
    reading: str
    max_abs_error: Optional[float]
    relative_error: Optional[float]
    sigmas: Optional[float] = None
    passes: Optional[bool] = None
    note: Optional[str] = None

    def to_json(self) -> dict:
        return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in asdict(self).items()}


def _array(values) -> np.ndarray:
    """A figure's values as floats, a null (a NaN on the wire) as NaN."""
    if isinstance(values, list):
        values = [math.nan if v is None else v for v in values]
    return np.asarray(math.nan if values is None else values, dtype=np.float64)


def figures(document: Mapping, arrays: Optional[Mapping[str, np.ndarray]] = None) -> Dict[str, Figure]:
    """`document`'s figures by name (see the module docstring); `arrays`, those of `ARRAYS` it
    carries by reference, read (an inline array is read from the document itself)."""
    arrays = dict(arrays or {})
    out: Dict[str, Figure] = {}
    if document.get("npv") is not None:
        out["npv"] = Figure(_array(document["npv"]))
    for row in document.get("trades", []):
        prefix = f"trades/{row['trade_id']}"
        if row.get("npv") is not None:
            out[f"{prefix}/npv"] = Figure(_array(row["npv"]))
        greeks = row.get("greeks") or {}
        for name, values in (greeks.get("values") or {}).items():
            out[f"{prefix}/greeks/{name}"] = Figure(_array(values))
        if greeks.get("theta") is not None:
            out[f"{prefix}/greeks/theta"] = Figure(_array(greeks["theta"]))
        if row.get("exposure"):
            out.update(_profile(f"exposure/{prefix}", row["exposure"]))
    risk = document.get("market_risk")
    if risk:
        for name, value in risk["risk"].items():
            if _RISK_FIGURE.match(name):
                out[f"market_risk/{name}"] = Figure(_array(value))
        out["market_risk/base_npv"] = Figure(_array(risk["base_npv"]))
        for trade in risk["trades"]:
            out[f"market_risk/trades/{trade['trade_id']}/base_npv"] = Figure(_array(trade["base_npv"]))
    exposure = document.get("exposure")
    if exposure:
        out.update(_profile("exposure/netting_set", exposure["netting_set"]))
    for name, (section, key) in ARRAYS.items():
        output = (document.get(section) or {}).get(key)
        if output is None:
            continue
        values = arrays[name] if output["form"] == "artifact" else _array(output["values"])
        out[name] = Figure(np.asarray(values, dtype=np.float64), drawn=section == "exposure")
    if "market_risk/pnl" in out:
        out["market_risk/portfolio_pnl"] = Figure(out["market_risk/pnl"].values.sum(axis=1))
    for currency, calibration in ((document.get("calibration") or {}).get("currencies") or {}).items():
        out[f"calibration/{currency}/sigma"] = Figure(_array(calibration["sigma_values"]))
    return out


def _profile(prefix: str, profile: Mapping) -> Dict[str, Figure]:
    out = {}
    for name in PROFILE_FIGURES:
        if profile.get(name) is not None:
            error = profile.get(f"{name}_standard_error") if name in _WITH_ERRORS else None
            out[f"{prefix}/{name}"] = Figure(_array(profile[name]), drawn=True,
                                             standard_error=None if error is None else _array(error))
    for name, values in profile.get("pfe", {}).items():
        out[f"{prefix}/{name}"] = Figure(_array(values), drawn=True)
    return out


def compare(candidate: Mapping[str, Figure], oracle: Mapping[str, Figure], *, same_paths: bool,
            tolerance: Tolerance = Tolerance()) -> Dict[str, FigureComparison]:
    """Every figure both runs have, the candidate's against the oracle's (see the module
    docstring); `same_paths` whether the two runs drew the same random numbers (one engine)."""
    return {name: _compare(candidate[name], oracle[name], same_paths, tolerance)
            for name in sorted(candidate) if name in oracle}


def _compare(candidate: Figure, oracle: Figure, same_paths: bool, tolerance: Tolerance) -> FigureComparison:
    a, b = candidate.values, oracle.values
    if a.shape != b.shape:
        return FigureComparison(UNJUDGED, None, None, note=f"shapes differ: {list(a.shape)} against {list(b.shape)}")
    if np.any(np.isnan(a) != np.isnan(b)):
        return FigureComparison(EXACT, math.inf, math.inf, passes=False, note="NaN in one run only")
    a, b = np.nan_to_num(a, nan=0.0), np.nan_to_num(b, nan=0.0)  # NaN in both agrees
    difference = np.abs(a - b)
    scale = float(np.max(np.abs(b), initial=0.0))
    largest = float(np.max(difference, initial=0.0))
    relative = largest / scale if scale else (0.0 if largest == 0.0 else math.inf)
    allowed = tolerance.atol + tolerance.rtol * scale
    if same_paths or not (candidate.drawn and oracle.drawn):
        return FigureComparison(EXACT, largest, relative, passes=largest <= allowed)
    errors = [e for e in (candidate.standard_error, oracle.standard_error) if e is not None]
    if not errors:
        return FigureComparison(SAMPLING, largest, relative,
                                note="drawn from each run's own paths, and neither run gives its standard error")
    combined = np.sqrt(sum(e ** 2 for e in errors)) if len(errors) == 2 else errors[0] * math.sqrt(2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigmas = np.where(combined > 0.0, difference / combined, np.where(difference <= allowed, 0.0, math.inf))
    worst = float(np.max(sigmas, initial=0.0))
    return FigureComparison(SAMPLING, largest, relative, sigmas=worst, passes=worst <= tolerance.sampling_sigmas)


def attribution(candidate: Mapping[str, Figure], oracle: Mapping[str, Figure]) -> Optional[dict]:
    """The P&L attribution test between two runs' portfolio P&Ls on the same scenarios (decision
    A-11's thresholds): Spearman's rank correlation, the Kolmogorov-Smirnov statistic and whether
    both are in the green zone; None without market risk in both."""
    if "market_risk/portfolio_pnl" not in candidate or "market_risk/portfolio_pnl" not in oracle:
        return None
    from scipy import stats

    x, y = oracle["market_risk/portfolio_pnl"].values, candidate["market_risk/portfolio_pnl"].values
    if x.shape != y.shape:
        return None
    standard = json.loads(ACCEPTANCE.read_text(encoding="utf-8"))["pla"]
    spearman = float(stats.spearmanr(x, y).statistic)
    ks = float(stats.ks_2samp(x, y).statistic)
    return {"spearman": spearman, "kolmogorov_smirnov": ks, "spearman_above": standard["spearman_above"],
            "ks_below": standard["ks_below"],
            "green": bool(spearman > standard["spearman_above"] and ks < standard["ks_below"])}
