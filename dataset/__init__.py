"""
Synthetic datasets for the engine: market data and a portfolio of swaps and swaptions, written as
run requests (`POST /runs`, `engine.api.requests.RunRequestSchema`) with the configuration every
requested analytic needs.

  * `dataset.market`: today's market and its daily history, simulated from a seed;
  * `dataset.trades`: a book built up over past years on that history;
  * `dataset.request`: the run configuration, the checks, and the files written;
  * `dataset.reference.json`: the statistics of real markets and trades both draw from, and
    `dataset.calibrate`, which rebuilds it from public sources.

`python -m dataset --help` lists the commands; `dataset/README.md` describes them. `dataset`
imports the engine; the engine never imports `dataset` (`tests/test_dataset.py`).
"""
import functools
import json
from pathlib import Path

#: The currencies generated: those with both enough reported trades and a free daily curve history.
CURRENCIES = ("USD", "EUR", "GBP", "JPY")

REFERENCE_PATH = Path(__file__).resolve().parent / "reference.json"
#: Downloads and built requests (gitignored).
DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_DIR = DATA_DIR / "raw"
BUILT_DIR = DATA_DIR / "built"


@functools.lru_cache(maxsize=1)
def reference() -> dict:
    """The committed statistics (`dataset/reference.json`)."""
    return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
