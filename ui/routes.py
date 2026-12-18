"""
The portfolio routes of the UI's API (`ui.app`): the saved portfolios, and new ones from the dataset
generator (`dataset.build`), each a run request to compare.

    GET  /portfolios                 every saved portfolio: its id, trades by type, analytics, date
    GET  /portfolios/{id}            one, as its run request
    POST /portfolios/generate        a new one (`GenerateSchema`), saved under the generator's
                                     directory unless `save` is false; its run request(s)

**Saved portfolios** are the run requests (`*.json`, `*.json.gz`) under the directories of
`JAX_RISK_PORTFOLIOS` (separated as `PATH` is), by default the benchmark's book
(`benchmarks/data`) and the generator's builds (`dataset/data/built`). An id is a file's path
under its directory; nothing outside those files is served.
"""
import gzip
import json
import os
from pathlib import Path
from typing import Dict, List, Literal, Mapping, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

router = APIRouter()

#: The variable naming the directories of saved portfolios.
PORTFOLIOS_VARIABLE = "JAX_RISK_PORTFOLIOS"
_ROOT = Path(__file__).resolve().parents[1]
#: The analytics and trade types the generator writes.
_ANALYTICS = ("npv", "exposure", "sensitivities", "market_risk", "calibration")
_TRADE_TYPES = ("swap", "european", "bermudan", "american")


def portfolio_directories(environ: Optional[Mapping[str, str]] = None) -> List[Path]:
    """`JAX_RISK_PORTFOLIOS`'s directories, or the benchmark's and the generator's."""
    from dataset import BUILT_DIR

    text = (os.environ if environ is None else environ).get(PORTFOLIOS_VARIABLE, "").strip()
    return [Path(p) for p in text.split(os.pathsep) if p] if text else [_ROOT / "benchmarks" / "data", BUILT_DIR]


def _read(path: Path) -> dict:
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def portfolios(directories: Optional[List[Path]] = None) -> Dict[str, Path]:
    """Every saved portfolio's file, by id (`<directory name>/<path under it>`): the run requests
    under `directories` (`portfolio_directories`)."""
    found = {}
    for directory in directories if directories is not None else portfolio_directories():
        if not directory.is_dir():
            continue
        for path in sorted([*directory.rglob("*.json"), *directory.rglob("*.json.gz")]):
            if path.name in ("manifest.json", "market.json"):
                continue
            found[f"{directory.name}/{path.relative_to(directory).as_posix()}"] = path
    return found


def _summary(portfolio_id: str, path: Path) -> Optional[dict]:
    """A saved portfolio's id, size and contents; None for a file that is no run request."""
    try:
        body = _read(path)
    except (OSError, ValueError):
        return None
    if not isinstance(body, dict) or "market" not in body or "analytics" not in body:
        return None
    by_type: Dict[str, int] = {}
    for trade in body.get("portfolio", []):
        by_type[trade.get("trade_type", "?")] = by_type.get(trade.get("trade_type", "?"), 0) + 1
    return {"id": portfolio_id, "trades": sum(by_type.values()), "by_type": by_type, "analytics": body["analytics"],
            "asof": body["market"].get("asof"), "currencies": sorted(body["market"].get("currencies", {})),
            "bytes": path.stat().st_size}


@router.get("/portfolios")
def list_portfolios() -> list:
    """Every saved portfolio: its id, trade count by type, analytics, as-of date and currencies."""
    return [s for s in (_summary(i, p) for i, p in portfolios().items()) if s is not None]


@router.get("/portfolios/{portfolio_id:path}")
def get_portfolio(portfolio_id: str) -> dict:
    """A saved portfolio, as its run request."""
    path = portfolios().get(portfolio_id)
    if path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"no saved portfolio {portfolio_id!r}")
    return _read(path)


class GenerateSchema(BaseModel):
    """The dataset generator's options (`dataset/README.md`): exact numbers by trade type (`mix`) or
    a total in the market's proportions (`trades`)."""
    model_config = ConfigDict(extra="forbid")
    trades: Optional[int] = Field(default=None, ge=1, le=100_000)
    mix: Optional[Dict[Literal[_TRADE_TYPES], int]] = None
    analytics: List[Literal[_ANALYTICS]] = Field(default_factory=lambda: ["npv"], min_length=1)
    currencies: Optional[List[str]] = None
    state: Literal["base", "random"] = "base"
    seed: int = Field(default=0, ge=0)
    counterparties: int = Field(default=1, ge=1, le=1000)
    max_age_years: float = Field(default=10.0, ge=0.0)
    samples: int = Field(default=1024, ge=2)
    name: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_.-]{1,80}$")
    save: bool = True


@router.post("/portfolios/generate")
async def generate_portfolio(options: GenerateSchema) -> dict:
    """A new portfolio from the dataset generator: its run request per counterparty, what its book
    holds, and its id once saved. Options the generator refuses are a 400 naming why."""
    return await run_in_threadpool(_generate, options)


def _generate(options: GenerateSchema) -> dict:
    from dataset import CURRENCIES, request
    from dataset.build import build
    from dataset.trades import describe

    mix = None if options.mix is None else {
        (kind if kind == "swap" else f"{kind}_swaption"): count for kind, count in options.mix.items()}
    from dataset import BUILT_DIR

    try:
        built = build(trades=options.trades, mix=mix, analytics=tuple(options.analytics), state=options.state,
                      seed=options.seed, counterparties=options.counterparties, max_age_years=options.max_age_years,
                      currencies=tuple(options.currencies or CURRENCIES), samples=options.samples, name=options.name)
        if options.save:
            target, manifest = request.write(built.name, built.market, built.books, options.analytics,
                                             options.samples, built.settings, BUILT_DIR)
            files = list(manifest["requests"])
            requests = [json.loads((target / f).read_text(encoding="utf-8")) for f in files]
        else:
            requests = [request.build_request(built.market, trades, options.analytics, options.samples)
                        for trades in built.books if trades]
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    saved = options.save and BUILT_DIR in portfolio_directories()
    return {"name": built.name, "settings": built.settings, "requests": requests,
            "book": describe([t for trades in built.books for t in trades], built.market),
            "id": f"{BUILT_DIR.name}/{target.relative_to(BUILT_DIR).as_posix()}/{files[0]}" if saved else None}
