"""
Test datasets for the engine: download public data, clean it, and build run requests from it.

Two kinds of dataset, both written as the HTTP API's run request (`POST /runs`,
`engine.api.requests.RunRequestSchema`) and checked by it before they are written:

  * **Swap data repository trades** (`dataset.ddr`): the real, anonymized trades published
    under CFTC Part 43 by DTCC's Public Price Dissemination service, one file per day. Swaps
    and European swaptions are converted to the engine's trades; today's curves are built from
    the same day's par swaps (`dataset.curves`) and FX spots come from the ECB.
  * **Synthetic portfolios** (`dataset.synthetic`): any number of swaps and European,
    Bermudan and American swaptions, drawn with the product, currency and tenor mix of the
    CFTC Weekly Swaps Report (`dataset.wsr`), reproducible from a seed.

`python -m dataset --help` lists the commands. Data lives in `dataset/data/` (`DATA_DIR`),
which is never committed: `raw/` holds the downloads as published, `clean/` the normalized
tables, `built/` one directory per run request.

`dataset` imports the engine; the engine never imports `dataset`
(`tests/test_dataset.py::test_the_engine_never_imports_dataset`).
"""
from pathlib import Path

#: Where downloads, cleaned tables and built requests go (gitignored).
DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"
BUILT_DIR = DATA_DIR / "built"
