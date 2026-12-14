"""
`python -m dataset <command>`: download, clean and build datasets (see `dataset/README.md`).

    python -m dataset download ddr --start 2026-12-07 --end 2026-12-11
    python -m dataset download wsr
    python -m dataset clean ddr --start 2026-12-07 --end 2026-12-11
    python -m dataset build ddr --asof 2026-12-11 --days 5
    python -m dataset build synthetic --trades 100000 --asof 2026-12-11

A build downloads and cleans what it needs that is not already in `dataset/data/`. JAX runs on
the CPU unless `JAX_PLATFORMS` says otherwise: building a dataset prices nothing.
"""
import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")


def _date(text: str) -> dt.date:
    return dt.date.fromisoformat(text)


def _window(args) -> tuple:
    end = args.end if getattr(args, "end", None) else args.asof
    start = args.start if getattr(args, "start", None) else end - dt.timedelta(days=7 * 400)
    if getattr(args, "days", None):
        from dataset.download import dates
        start = end
        while len(dates(start, end)) < args.days:
            start -= dt.timedelta(days=1)
    return start, end


def _clean(start: dt.date, end: dt.date, refresh: bool):
    from dataset import ddr, download
    paths = download.download_ddr(download.dates(start, end), refresh=refresh)
    if not paths:
        sys.exit(f"no DDR reports from {start} to {end}")
    name = f"ddr_rates_{start:%Y%m%d}_{end:%Y%m%d}"
    path = ddr.clean_path(name)
    if refresh or not path.exists():
        ddr.clean_reports(paths, name)
    return path


def cmd_download(args):
    from dataset import download
    if args.source == "ddr":
        download.download_ddr(download.dates(args.start, args.end), refresh=args.refresh)
    else:
        print(download.download_wsr(refresh=args.refresh))


def cmd_clean(args):
    print(_clean(args.start, args.end, args.refresh))


def cmd_build(args):
    from dataset import ddr, download, portfolio, synthetic, wsr
    analytics = args.analytics.split(",")
    if args.kind == "ddr":
        start, end = _window(args)
        frame = ddr.load_clean([_clean(start, end, args.refresh)])
        day = args.asof.isoformat()
        curve_from = (args.asof - dt.timedelta(days=args.curve_days - 1)).isoformat()
        quotes = frame[(frame["execution_date"] >= curve_from) & (frame["execution_date"] <= day)]
        currencies = args.currencies.split(",") if args.currencies else None
        fx = download.download_ecb_fx(currencies or sorted(frame["currency"].unique()),
                                      args.asof - dt.timedelta(days=10), args.asof, refresh=args.refresh)
        market, report = portfolio.market_from_ddr(quotes, day, currencies, fx, vols=args.vols)
        trades, skipped, filled = portfolio.ddr_trades(frame, market, args.seed, args.max_trades)
        manifest = {"kind": "ddr", "asof": day, "seed": args.seed, "trades_from": [start.isoformat(), end.isoformat()],
                    "curves_from": [curve_from, day], "sources": ["DTCC PPD CFTC cumulative rates reports",
                                                                 "ECB euro foreign exchange reference rates"],
                    "left_out": dict(skipped), "filled_in": dict(filled), "market": report}
        name = args.name or f"ddr_{args.asof:%Y%m%d}"
    else:
        mix = wsr.load(args.mix) if args.mix else wsr.DEFAULT_MIX
        styles = dict(item.split("=") for item in args.styles.split(","))
        spec = synthetic.Spec(trades=args.trades, asof=args.asof.isoformat(), seed=args.seed, mix=mix,
                              other_currencies=tuple(c for c in args.other_currencies.split(",") if c),
                              option_styles={k: float(v) for k, v in styles.items()})
        if args.market:
            market = json.loads(Path(args.market).read_text(encoding="utf-8"))
            if market["asof"] != spec.asof:
                sys.exit(f"the market is on {market['asof']}, not {spec.asof}")
            source = str(args.market)
        else:
            needed = sorted({c for p in synthetic.PRICED_PRODUCTS if p in mix["by_currency"]
                             for c in synthetic.currency_weights(mix, p, spec.other_currencies)})
            market, source = synthetic.synthetic_market(spec.asof, needed), "synthetic (Nelson-Siegel, static FX)"
        trades = synthetic.generate(spec, market)
        manifest = synthetic.manifest(spec, source)
        name = args.name or f"synthetic_{args.trades}_{args.asof:%Y%m%d}_seed{args.seed}"
    portfolio.write_request(name, market, trades, manifest, analytics=analytics,
                            out_dir=Path(args.out) if args.out else None)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m dataset", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="download raw data into dataset/data/raw")
    download.add_argument("source", choices=("ddr", "wsr"))
    download.add_argument("--start", type=_date)
    download.add_argument("--end", type=_date)
    download.add_argument("--refresh", action="store_true", help="download again what is already there")
    download.set_defaults(run=cmd_download)

    clean = commands.add_parser("clean", help="clean downloaded DDR reports into dataset/data/clean")
    clean.add_argument("source", choices=("ddr",))
    clean.add_argument("--start", type=_date, required=True)
    clean.add_argument("--end", type=_date, required=True)
    clean.add_argument("--refresh", action="store_true")
    clean.set_defaults(run=cmd_clean)

    build = commands.add_parser("build", help="build a run request into dataset/data/built/<name>")
    build.add_argument("kind", choices=("ddr", "synthetic"))
    build.add_argument("--asof", type=_date, required=True, help="the valuation date (the market's)")
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--name", help="the output directory's name")
    build.add_argument("--out", help="write under this directory instead of dataset/data/built")
    build.add_argument("--analytics", default="npv", help="comma-separated analytics of the request")
    build.add_argument("--refresh", action="store_true")
    group = build.add_argument_group("ddr")
    group.add_argument("--days", type=int, default=1, help="trades from this many weekdays ending on --asof")
    group.add_argument("--curve-days", type=int, default=1, help="par quotes from this many days ending on --asof")
    group.add_argument("--currencies", help="comma-separated; default every currency the data gives a market for")
    group.add_argument("--max-trades", type=int, help="a seeded sample of at most this many trades")
    group.add_argument("--vols", choices=("default", "scaled"), default="default",
                       help="the illustrative surface, or scaled to vols implied by swaption premiums")
    group = build.add_argument_group("synthetic")
    group.add_argument("--trades", type=int, default=1000)
    group.add_argument("--mix", help="a Weekly Swaps Report page (.html) or mix (.json); default the built-in one")
    group.add_argument("--market", help="a market.json to price on (e.g. a DDR build's); default synthetic")
    group.add_argument("--other-currencies", default="CAD,CHF", help="where the report's 'Other' currencies go")
    group.add_argument("--styles", default="european_swaption=0.7,bermudan_swaption=0.2,american_swaption=0.1")
    build.set_defaults(run=cmd_build)

    args = parser.parse_args(argv)
    if args.command == "download" and args.source == "ddr" and not (args.start and args.end):
        parser.error("download ddr needs --start and --end")
    args.run(args)


if __name__ == "__main__":
    main()
