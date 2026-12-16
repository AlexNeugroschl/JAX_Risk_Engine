"""
`python -m dataset <command>` (see `dataset/README.md`):

    python -m dataset build --trades 1000
    python -m dataset build --mix swap=500,european=300,american=200
    python -m dataset build --trades 1000 --analytics npv,exposure,sensitivities,market_risk,calibration
    python -m dataset build --trades 5000 --state random --seed 7 --counterparties 10
    python -m dataset markets --count 1000
    python -m dataset calibrate --end 2026-12-11

`build` and `markets` work offline from `dataset/reference.json`; `calibrate` downloads public data
and rewrites it. JAX runs on the CPU unless `JAX_PLATFORMS` says otherwise: nothing is priced here.
"""
import argparse
import datetime as dt
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")


def _names(text: str) -> tuple:
    return tuple(name.strip() for name in text.split(",") if name.strip())


def _styles(text: str) -> dict:
    shares = dict(item.split("=") for item in _names(text))
    return {f"{k.removesuffix('_swaption')}_swaption": float(v) for k, v in shares.items()}


def _mix(text: str) -> dict:
    counts = {}
    for item in _names(text):
        kind, _, count = item.partition("=")
        kind = kind if kind == "swap" else f"{kind.removesuffix('_swaption')}_swaption"
        if kind in counts or not count.isdigit():
            raise argparse.ArgumentTypeError(f"give each trade type once with a whole number, as swap=500; got {item!r}")
        counts[kind] = int(count)
    return counts


def cmd_build(args):
    from dataset import market, request, trades

    # What the book holds: exact numbers, or a total in the market's proportions.
    if args.mix is not None:
        holds = {"mix": args.mix}
    else:
        holds = {"trades": 1000 if args.trades is None else args.trades}
        holds.update({k: getattr(args, k) for k in ("products", "styles") if getattr(args, k) is not None})
    spec = trades.BookSpec(**holds, seed=args.seed, currencies=args.currencies, max_age_years=args.max_age_years,
                           termination_rate=args.termination_rate, counterparties=args.counterparties)
    days = trades.history_days(args.max_age_years)
    if "market_risk" in args.analytics:
        days = max(days, request.RISK_HISTORY_DAYS + request.RISK_HORIZON_DAYS)
    today = market.simulate(args.asof, args.seed, args.state, days)
    books = trades.generate(spec, today)
    settings = {"asof": args.asof, "state": args.state, "seed": args.seed, "trades": spec.trades,
                "currencies": list(spec.currencies),
                **({"mix": dict(spec.mix)} if spec.mix is not None else
                   {"products": list(spec.products), "styles": dict(spec.styles)}),
                "max_age_years": spec.max_age_years, "termination_rate": spec.termination_rate,
                "counterparties": spec.counterparties,
                "analytics": list(args.analytics), "samples": args.samples}
    size = (str(spec.trades) if spec.mix is None else
            "_".join(f"{kind.split('_')[0]}{count}" for kind, count in spec.mix.items()))
    name = args.name or f"{size}_{args.state}_seed{args.seed}"
    target, manifest = request.write(name, today, books, args.analytics, args.samples, settings,
                                     Path(args.out) if args.out else None)
    print(f"{target}: {len(manifest['requests'])} request(s), {json.dumps(manifest['book']['by_product'])}")


def cmd_markets(args):
    from dataset import BUILT_DIR, market

    path = Path(args.out) if args.out else BUILT_DIR / f"markets_{args.count}_seed{args.seed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for seed in range(args.seed, args.seed + args.count):
            handle.write(json.dumps(market.simulate(args.asof, seed, "random").wire()) + "\n")
    print(f"{path}: {args.count} markets, one per line")


def cmd_calibrate(args):
    from dataset import calibrate

    calibrate.write(calibrate.calibrate(args.end, refresh=args.refresh))


def main(argv=None):
    from dataset import CURRENCIES, REFERENCE_PATH, reference

    parser = argparse.ArgumentParser(prog="python -m dataset", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    # Calibrating must work without the file it writes.
    asof = reference()["asof"] if REFERENCE_PATH.exists() else None

    build = commands.add_parser("build", help="a market and a book, as run requests")
    build.add_argument("--trades", type=int, help="how many, in the market's proportions (default 1000)")
    build.add_argument("--mix", type=_mix, help="exact numbers instead, of any of swap, european, bermudan, american: "
                                                "swap=500,european=300,american=200")
    build.add_argument("--analytics", type=_names, default=("npv",),
                       help="comma-separated: npv, exposure, sensitivities, market_risk, calibration")
    build.add_argument("--state", choices=("base", "random"), default="base",
                       help="the reference day's market, or another plausible one drawn from the seed")
    build.add_argument("--asof", default=asof, help="a TARGET business day, YYYY-MM-DD (default %(default)s)")
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--counterparties", type=int, default=1, help="one request is written for each")
    build.add_argument("--max-age-years", type=float, default=10.0, help="0 for a book of new trades")
    build.add_argument("--termination-rate", type=float, default=1.0,
                       help="trades ending early: exp(-rate) survive a year (default %(default)s)")
    build.add_argument("--currencies", type=_names, default=CURRENCIES)
    build.add_argument("--products", type=_names, help="some of OIS, Fixed-Float, Swaption (default all)")
    build.add_argument("--styles", type=_styles,
                       help="shares of the swaptions (default european=0.7,bermudan=0.2,american=0.1)")
    build.add_argument("--samples", type=int, default=1024, help="exposure paths")
    build.add_argument("--name", help="the output directory's name")
    build.add_argument("--out", help="write under this directory instead of dataset/data/built")
    build.set_defaults(run=cmd_build)

    markets = commands.add_parser("markets", help="many random market states, one JSON object per line")
    markets.add_argument("--count", type=int, default=1000)
    markets.add_argument("--asof", default=asof)
    markets.add_argument("--seed", type=int, default=0, help="the first state's seed; the rest follow")
    markets.add_argument("--out", help="the file to write")
    markets.set_defaults(run=cmd_markets)

    calibrate = commands.add_parser("calibrate", help="rebuild dataset/reference.json from public data")
    calibrate.add_argument("--end", type=dt.date.fromisoformat, required=True, help="the reference day, YYYY-MM-DD")
    calibrate.add_argument("--refresh", action="store_true", help="download again what is already there")
    calibrate.set_defaults(run=cmd_calibrate)

    args = parser.parse_args(argv)
    if args.command == "build" and args.mix is not None:
        for other in ("trades", "products", "styles"):
            if getattr(args, other) is not None:
                parser.error(f"--mix already says what the book holds; leave out --{other}")
    args.run(args)


if __name__ == "__main__":
    main()
