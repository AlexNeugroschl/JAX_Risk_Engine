"""
A dataset built from its options (`build`): today's market, the book on it, and the settings that
reproduce them. `python -m dataset build` writes it (`dataset.request.write`); the UI's API
(`ui.routes`) returns it as run requests.
"""
from dataclasses import dataclass
from typing import List, Mapping, Optional, Sequence

from dataset import CURRENCIES, reference
from dataset import market as markets, request, trades as books


@dataclass(frozen=True)
class Built:
    """A built dataset: its market, its book (one list of trades per counterparty), the settings
    that reproduce it, and a name for it."""
    market: "markets.SyntheticMarket"
    books: List[List[dict]]
    settings: dict
    name: str


def build(*, trades: Optional[int] = None, mix: Optional[Mapping[str, int]] = None,
          products: Optional[Sequence[str]] = None, styles: Optional[Mapping[str, float]] = None,
          analytics: Sequence[str] = ("npv",), state: str = "base", asof: Optional[str] = None, seed: int = 0,
          counterparties: int = 1, max_age_years: float = 10.0, termination_rate: float = 1.0,
          currencies: Sequence[str] = CURRENCIES, samples: int = 1024, name: Optional[str] = None) -> Built:
    """The dataset of these options (`dataset/README.md`, Build options): exact numbers by trade type
    (`mix`) or a total in the market's proportions (`trades`, 1000 by default)."""
    holds = {"mix": dict(mix)} if mix is not None else {
        "trades": 1000 if trades is None else trades,
        **({"products": tuple(products)} if products is not None else {}),
        **({"styles": dict(styles)} if styles is not None else {})}
    spec = books.BookSpec(**holds, seed=seed, currencies=tuple(currencies), max_age_years=max_age_years,
                          termination_rate=termination_rate, counterparties=counterparties)
    asof = asof or reference()["asof"]
    days = books.history_days(max_age_years)
    if "market_risk" in analytics:
        days = max(days, request.RISK_HISTORY_DAYS + request.RISK_HORIZON_DAYS)
    today = markets.simulate(asof, seed, state, days)
    settings = {"asof": asof, "state": state, "seed": seed, "trades": spec.trades, "currencies": list(spec.currencies),
                **({"mix": dict(spec.mix)} if spec.mix is not None else
                   {"products": list(spec.products), "styles": dict(spec.styles)}),
                "max_age_years": spec.max_age_years, "termination_rate": spec.termination_rate,
                "counterparties": spec.counterparties, "analytics": list(analytics), "samples": samples}
    size = (str(spec.trades) if spec.mix is None else
            "_".join(f"{kind.split('_')[0]}{count}" for kind, count in spec.mix.items()))
    return Built(today, books.generate(spec, today), settings, name or f"{size}_{state}_seed{seed}")
