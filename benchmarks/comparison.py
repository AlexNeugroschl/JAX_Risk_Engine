"""The benchmark: the engine against ORE and against itself, through the API as the system runs.

    python -m benchmarks.comparison --help

Each workload, count and seed is one comparison call (`POST /comparisons`, decision A-31): the
workload's run request once, a variant per backend and format named (`--variants cpu:float64
gpu:bfloat16 ...`) and ORE (`--ore`), each an ordinary run on a host of its backend, compared
against the oracles (ORE, and the engine's float64 on a CPU) by the API itself. The benchmark
writes each comparison's document, `comparison.json` and `report.md` across the seeds: each
variant's first and warm run times as its host measured them, its speedups, its accuracy against
each oracle, and for market risk decision A-11's Basel reading over three or more seeds.

The API is `--api URL`, or one this command starts on the job queue `--queue` (by default in
`--out`), its worker split into `--cpu-devices` CPU devices; runs for another backend go to the hosts
`JAX_RISK_BACKENDS` names. ORE's baseline takes hours at the timed counts, so it is run once and kept:
`--ore-from DIR` names an earlier collection on the same queue, and each of its ORE runs is the oracle
of the matching workload, count and seed, until it is stale (the API refuses it then).
"""
import argparse
import contextlib
import dataclasses
import math
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time

from demos.benchmark_reporting import atomic_json, default_out, read_json
from engine.precision import COMPARISON_FORMATS

#: float64 is the engine's reference run; every other format is float32 throughout but for
#: pricing's matrix products, in the named format (`engine.precision.format_precision`).
FORMATS = COMPARISON_FORMATS
BACKENDS = ("cpu", "gpu", "tpu")
SMOKE_WORKLOADS = ("comparison_single", "comparison_portfolio")
WORKLOADS = (*SMOKE_WORKLOADS, "american_swaptions", "american_exposure")
#: Scenarios revalued in one call, more than a run's default of 256: each call has a fixed launch
#: cost on an accelerator. The grid engine takes fewer where its memory budget holds fewer.
BATCH_SIZE = 4096
#: The devices the local API's worker splits its CPU into (`jax-risk-worker --cpu-devices`): XLA runs
#: one program on a few cores. 8 on a 24-thread CPU took a recalibrated American's 128 scenarios from
#: 6.8 s to 3.4 s (2026-12-17); a power of two divides the counts.
CPU_DEVICES = min(8, 2 ** ((os.cpu_count() or 1).bit_length() - 1))
#: The variant names of ORE and of the engine's float64 on a CPU, the two oracles.
ORE, CPU_FLOAT64 = "ore", "cpu:float64"


def unsupported(variant):
    """Why a variant cannot run, or None: such a variant is reported, not submitted."""
    if variant == "tpu:float64":
        return "a TPU has no float64 units and the engine refuses its emulation; its runs are read against float64 on a CPU"
    return None


# --- the requests -------------------------------------------------------------------------------

def wire(value):
    """Dataclass inputs as API JSON, without deepcopying ORE's SWIG objects."""
    import numpy as np
    import ORE as ore

    if isinstance(value, ore.Date):
        return value.ISO()
    if isinstance(value, ore.Period):
        return str(value)
    if dataclasses.is_dataclass(value):
        return {f.name: wire(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {wire(k): wire(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [wire(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def request_body(campaign, paths, seed, batch_size=BATCH_SIZE):
    """The workload's run request at `paths` scenarios or paths from `seed`, at the default precision
    (each variant sets its own): a market-risk workload's (`market_risk_body`) or an exposure
    workload's (`exposure_body`)."""
    from engine.api.requests import RunRequestSchema

    trades = []
    for trade in campaign.trades:
        body = wire(trade)
        body.pop("evaluation_date")
        body["trade_type"] = trade.product
        trades.append(body)
    body = {"market": wire(campaign.market), "portfolio": trades,
            **(market_risk_body(campaign, paths, seed, batch_size) if campaign.kind == "market_risk"
               else exposure_body(campaign, paths, seed))}
    body["config"]["pricing"] = wire(campaign.pricing)
    schema = RunRequestSchema.model_validate(body)
    schema.check()
    return schema.model_dump(mode="json", exclude={"idempotency_key"})


def exposure_body(campaign, paths, seed):
    """The exposure analytic of the campaign's simulation at `paths` paths from `seed`: its models,
    dates and PFE quantile, and no cube (the profiles are what is compared; ORE writes no cube
    either unless asked, which slows its run)."""
    simulation = campaign.scenarios(paths, seed)
    models = {currency: {"model": "LGM", **wire(model)} for currency, model in simulation.ir.items()}
    return {"analytics": ["exposure"], "outputs": {"npv_cube": "none"},
            "config": {"models": {"ir": models, "bootstrap_tolerance": simulation.bootstrap_tolerance},
                       "simulation": {"dates": [d.ISO() for d in simulation.dates], "samples": simulation.samples,
                                      "seed": simulation.seed, "curve_tenors": list(simulation.curve_tenors),
                                      "swaption_vol_decay": simulation.swaption_vol_decay},
                       "exposure": {"pfe_quantiles": list(campaign.pfe_quantiles)}}}


def market_risk_body(campaign, paths, seed, batch_size):
    """The campaign's Monte Carlo shocks as a history whose overlapping moves are them, so every
    engine revalues the same scenarios (synthetic research inputs, not observed history)."""
    import numpy as np

    factors = campaign.scenarios(paths, seed)
    shifts = np.asarray(factors.shifts)
    horizon = campaign.horizon_days
    levels = np.empty((paths + horizon, shifts.shape[1]))
    levels[:horizon] = factors.factors.base_rates()
    for i, shift in enumerate(shifts):
        levels[i + horizon] = levels[i] + shift
    return {"analytics": ["market_risk"], "outputs": {"pnl": "artifact"},
            "config": {"market_risk": {"quantiles": list(campaign.quantiles), "batch_size": batch_size,
                                       "scenarios": {"source": "historical", "history": levels.tolist(),
                                                     "factors": factors.factors.labels(), "horizon_days": horizon}}}}


def variants(names, ore):
    """The comparison's variants: `backend:format` each (`engine.precision.format_precision`, float64
    the request's default), and ORE's."""
    from engine.api.requests import PrecisionSchema
    from engine.precision import format_precision

    out = {}
    for name in names:
        backend, fmt = name.split(":")
        out[name] = {"backend": backend} if fmt == "float64" else {
            "backend": backend, "precision": PrecisionSchema.from_dataclass(format_precision(fmt)).model_dump(mode="json")}
    if ore:
        out[ORE] = {"engine": "ore"}
    return out


def oracles(names, ore, earlier):
    """ORE (a variant, or an earlier run of it) and the engine's float64 on a CPU, those present."""
    out = [ORE] if ore else ([{"name": ORE, "run_id": earlier}] if earlier else [])
    return out + ([CPU_FLOAT64] if CPU_FLOAT64 in names else [])


# --- the API ------------------------------------------------------------------------------------

@contextlib.contextmanager
def local_api(directory, queue, cpu_devices, timeout):
    """An API on a loopback port over the job queue `queue`, its logs in `directory` and its worker's
    CPU split into `cpu_devices` devices; yields its URL. The process tree is stopped on exit."""
    from engine.api.worker import cpu_devices_environment

    env = dict(os.environ, JAX_RISK_JOB_QUEUE=str(queue), JAX_RISK_WORKER_LOCK=str(Path(queue).with_suffix(".lock")),
               JAX_RISK_RETENTION_DAYS="off")
    env.update(cpu_devices_environment(cpu_devices, env))
    for name in ("JAX_RISK_PROFILE_DIR", "JAX_RISK_PROFILE_PHASE", "JAX_DEFAULT_DEVICE"):
        env.pop(name, None)  # profiling would change what is timed
    address = directory / "address.json"
    address.unlink(missing_ok=True)
    with _service([sys.executable, "-m", "benchmarks.comparison", "--serve", str(directory)], env,
                  directory / "server.log") as process:
        deadline = time.monotonic() + timeout
        while not address.exists():
            if process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"the API did not start; see {directory / 'server.log'}")
            time.sleep(0.1)
        yield read_json(address)["url"]


def serve(directory):
    """The local API's process: a private loopback port, bound before uvicorn starts (no race)."""
    import uvicorn

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    atomic_json(Path(directory) / "address.json", {"url": f"http://127.0.0.1:{sock.getsockname()[1]}"})
    try:
        uvicorn.Server(uvicorn.Config("engine.api.app:app", log_level="warning")).run(sockets=[sock])
    finally:
        sock.close()


@contextlib.contextmanager
def _service(command, env, log_path):
    """Own a process and its descendants (a Windows virtual environment's launcher included)."""
    from demos.worker_process import WindowsJob

    job = WindowsJob() if os.name == "nt" else None
    with log_path.open("w", encoding="utf-8") as log:
        process = None
        try:
            process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT,
                                       creationflags=0x00000004 | subprocess.CREATE_NO_WINDOW if job else 0,
                                       start_new_session=job is None)
            if job:
                job.attach(process)
                job.resume(process)
            yield process
        finally:
            if job:
                job.close()
            elif process is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
            if process is not None:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def compare(client, body, timeout):
    """One comparison through the API: submitted, waited for; its status document."""
    response = client.post("/comparisons", json=body)
    if response.status_code != 202:
        raise RuntimeError(f"the API refused the comparison: {response.status_code} {response.text}")
    comparison_id = response.json()["comparison_id"]
    deadline = time.monotonic() + timeout
    while True:
        status = client.get(f"/comparisons/{comparison_id}", params={"wait": 30}).json()
        if status["status"] == "done":
            return status
        if time.monotonic() > deadline:
            client.post(f"/comparisons/{comparison_id}/cancel")
            raise TimeoutError(f"comparison {comparison_id} did not finish in {timeout} s; cancelled")


def risk_values(client, status):
    """Each variant's VaR and ES (its first run's), for decision A-11's reading over seeds."""
    out = {}
    for run in status["runs"]:
        if run["repeat"] == 0 and run["status"] == "done":
            result = client.get(f"/runs/{run['local_id']}").json()["result"]
            if result.get("market_risk"):
                out[run["variant"]] = {k: v for k, v in result["market_risk"]["risk"].items()
                                       if k.startswith(("VaR_", "ES_")) and k.count("_") == 1}
    return out


# --- collection ---------------------------------------------------------------------------------

def collect(args, url):
    import httpx
    from tests.support.precision_campaigns import COMPARISON_CAMPAIGNS

    earlier = _earlier_ore(args.ore_from)
    points = []
    with httpx.Client(base_url=url, timeout=60.0, trust_env=False) as client:
        for workload in args.workloads:
            campaign = COMPARISON_CAMPAIGNS[workload]()
            for count in sorted(args.paths):
                for seed in args.seeds:
                    point = {"workload": workload, "kind": campaign.kind, "paths": count, "seed": seed}
                    names = [v for v in args.variants if not unsupported(v)]
                    point["unsupported"] = {v: unsupported(v) for v in args.variants if unsupported(v)}
                    ore_run = earlier.get((workload, count, seed))
                    if args.ore_from and ore_run is None:
                        raise ValueError(f"{args.ore_from} has no ORE run of {workload} at {count} seed {seed}")
                    body = {"request": request_body(campaign, count, seed, args.batch_size),
                            "variants": variants(names, args.ore),
                            "oracles": oracles(names, args.ore, ore_run), "repeats": args.repeats, "keep": True,
                            "tolerance": {"rtol": args.rtol, "atol": args.atol}}
                    print(f"Comparing {workload} at {count}, seed {seed}: {', '.join(body['variants'])}", flush=True)
                    try:
                        status = compare(client, body, args.timeout)
                        point.update(status=status, risk=risk_values(client, status))
                    except (RuntimeError, TimeoutError, OSError) as exc:
                        point["error"] = str(exc)
                    atomic_json(args.out / workload / str(count) / f"seed-{seed}.json", point)
                    points.append(point)
                    write_report(args.out, points, args)
    return points


def _earlier_ore(directory):
    """`(workload, count, seed) -> ORE's run id` of an earlier collection, or nothing."""
    if directory is None:
        return {}
    out = {}
    for point in read_json(Path(directory) / "comparison.json")["points"]:
        ore = ((point.get("status") or {}).get("result") or {}).get("variants", {}).get(ORE)
        done = [run for run in (ore or {}).get("runs", []) if run["repeat"] == 0 and run["status"] == "done"]
        if ore and (ore.get("earlier_run") or done):
            out[(point["workload"], point["paths"], point["seed"])] = ore.get("earlier_run") or done[0]["local_id"]
    return out


# --- the report ---------------------------------------------------------------------------------

def summarize(points, statistical):
    """Rows of the report: per workload, count and variant, across the seeds."""
    rows = []
    for key in dict.fromkeys((p["workload"], p["paths"]) for p in points):
        group = [p for p in points if (p["workload"], p["paths"]) == key]
        documents = [p["status"]["result"] for p in group if p.get("status")]
        names = list(dict.fromkeys(n for d in documents for n in d["variants"]))
        for name in names:
            entries = [d["variants"][name] for d in documents if name in d["variants"]]
            timing = [e["timing"] for e in entries]
            row = {"workload": key[0], "paths": key[1], "variant": name, "seeds": len(entries),
                   "engine": entries[0].get("engine_identity", {}).get("name") or entries[0].get("engine"),
                   "devices": entries[0].get("devices"), "products": entries[0].get("products"),
                   "first_seconds": _median(t["first_seconds"] for t in timing),
                   "warm_seconds": _median(t["warm_median_seconds"] for t in timing),
                   "earlier_run": any(e.get("earlier_run") for e in entries)}
            for oracle in (ORE, CPU_FLOAT64):
                pairs = [a for d in documents for a in d["accuracy"] if a["candidate"] == name and a["oracle"] == oracle]
                speed = [s["speedup"] for d in documents for s in d["speedups"]
                         if s["candidate"] == name and s["oracle"] == oracle]
                row[oracle] = None if not pairs else {
                    "passes": all(a["passes"] for a in pairs) if all(a["passes"] is not None for a in pairs) else None,
                    "worst_relative_error": _largest(a["worst_relative_error"] for a in pairs),
                    "worst_sigmas": _largest(a["worst_sigmas"] for a in pairs),
                    "attribution_green": all(a["attribution"]["green"] for a in pairs) if all(
                        a["attribution"] for a in pairs) else None,
                    "speedup": _median(speed)}
            row["basel"] = basel(group, name, statistical)
            rows.append(row)
    return rows


def basel(group, name, statistical):
    """Decision A-11's statistical rule over the seeds, against ORE: the root mean square VaR or ES
    error as a share of the figure's spread over ORE's seeds (at most `statistical` passes); None
    below three seeds or without market risk."""
    import numpy as np

    pairs = [(p["risk"][ORE], p["risk"][name]) for p in group if ORE in p.get("risk", {}) and name in p.get("risk", {})]
    if len(pairs) < 3 or name == ORE:
        return None
    shares = []
    for figure in pairs[0][0]:
        ore = np.asarray([a[figure] for a, _ in pairs], dtype=float)
        mine = np.asarray([b[figure] for _, b in pairs], dtype=float)
        error, spread = float(np.sqrt(np.mean((mine - ore) ** 2))), float(np.std(ore, ddof=1))
        shares.append(0.0 if error == 0.0 else error / spread if spread else math.inf)
    share = max(shares)
    return {"error_share": share, "passes": share <= statistical}


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def _largest(values):
    values = [v for v in values if v is not None]
    return max(values) if values else None


def write_report(directory, points, args):
    """`comparison.json` (every comparison's document) and `report.md`."""
    from tests.support.precision_evidence import Standard

    rows = summarize(points, Standard.load().statistical)
    atomic_json(directory / "comparison.json", {"schema_version": 3, "transport": "comparisons", "points": points,
                                                "rows": rows, "arguments": _arguments(args)})
    number = lambda v, form=".3f": "—" if v is None else f"{v:{form}}"  # noqa: E731

    def accuracy(entry):
        if entry is None:
            return "—", "—"
        verdict = {True: "PASS", False: "FAIL", None: "unjudged"}[entry["passes"]]
        error = (f"{number(entry['worst_relative_error'], '.2e')}" +
                 (f", {number(entry['worst_sigmas'], '.2f')} SE" if entry["worst_sigmas"] is not None else ""))
        return f"{verdict} ({error})", number(entry["speedup"], ".2f")

    lines = ["# Benchmark: the engine against ORE and itself, through the API", "",
             "Each workload, count and seed is one comparison call (POST /comparisons, decision A-31): every variant an "
             "ordinary run on a host of its backend, its time measured by that host's worker (first run with its "
             "compilation; warm runs after). Medians over the seeds.",
             "Accuracy: PASS or FAIL against each oracle with the worst relative error of the exact readings and, for "
             "exposure against ORE (each engine on its own paths, X-1), the worst difference in Monte Carlo standard "
             "errors. Basel (market risk, three seeds or more): decision A-11's VaR/ES error share of ORE's spread.",
             "Speedup: the oracle's seconds over the variant's (warm medians where there are warm runs). Shown whatever "
             "the accuracy beside it.", ""]
    problems = [f"{p['workload']} {p['paths']} seed {p['seed']}: {problem}" for p in points
                for problem in ([p["error"]] if p.get("error") else (p["status"]["result"]["problems"]
                                                                       if p.get("status") else []))]
    problems += [f"{p['workload']}: {v}: {reason}" for p in points for v, reason in p.get("unsupported", {}).items()]
    if problems:
        lines += ["## Problems", ""] + [f"- {p}" for p in dict.fromkeys(problems)] + [""]
    warnings = {}
    for p in points:
        for w in ((p.get("status") or {}).get("result") or {}).get("warnings", []):
            warnings.setdefault(w["text"], set()).update(w["variants"])
    if warnings:
        lines += ["## The results' warnings", ""] + [f"- {', '.join(sorted(names))}: {text}"
                                                    for text, names in warnings.items()] + [""]
    lines += ["## Results", "",
              "| Workload | Count | Variant | Devices | Products | First s | Warm s | vs ORE | Speedup vs ORE | "
              "vs CPU float64 | Speedup vs CPU float64 | Basel |",
              "|---|---:|---|---|---|---:|---:|---|---:|---|---:|---|"]
    for row in rows:
        ore_accuracy, ore_speed = accuracy(row[ORE])
        cpu_accuracy, cpu_speed = accuracy(row[CPU_FLOAT64])
        products = ", ".join(sorted({f"{k} {v}" for k, v in (row["products"] or {}).items()})) or "—"
        devices = ", ".join(row["devices"] or []) or "—"
        standard = row["basel"]
        label = "—" if standard is None else f"{standard['error_share']:.2%}: {'PASS' if standard['passes'] else 'FAIL'}"
        name = row["variant"] + (" (earlier run)" if row["earlier_run"] else "")
        lines.append(f"| {row['workload']} | {row['paths']} | {name} | {devices} | {products} | "
                     f"{number(row['first_seconds'])} | {number(row['warm_seconds'])} | {ore_accuracy} | {ore_speed} | "
                     f"{cpu_accuracy} | {cpu_speed} | {label} |")
    lines += ["", "Every comparison's document (each figure's reading, the runs and their hosts): "
              "[comparison.json](comparison.json).", ""]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return rows


def _arguments(args):
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m benchmarks.comparison", description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, help="collection directory (default: a fresh one under output/comparison/)")
    parser.add_argument("--api", help="the API to send the comparisons to (default: start one on this machine)")
    parser.add_argument("--queue", type=Path, help="the started API's job queue (default: jobs.sqlite3 in --out); "
                                                   "the same queue as an earlier collection's to reuse its runs")
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=list(SMOKE_WORKLOADS))
    parser.add_argument("--paths", type=int, nargs="+", default=[128])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--variants", nargs="+", default=[CPU_FLOAT64, "cpu:float32"],
                        help="backend:format each, e.g. cpu:float64 gpu:bfloat16 tpu:float8_e4m3fn")
    parser.add_argument("--ore", action="store_true", help="run ORE as a variant (the oracle)")
    parser.add_argument("--ore-from", type=Path, help="an earlier collection whose ORE runs are the oracles")
    parser.add_argument("--repeats", type=int, default=1, help="warm runs of each variant after the first")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="market risk's scenarios revalued in one call (default %(default)s)")
    parser.add_argument("--cpu-devices", type=int, default=CPU_DEVICES,
                        help="devices the local API's worker splits its CPU into (default %(default)s)")
    parser.add_argument("--expected-gpu", help="a GPU variant must run on this GPU model, e.g. H100")
    parser.add_argument("--timeout", type=float, default=12 * 3600, help="seconds per comparison")
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-8)
    parser.add_argument("--serve", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.serve:
        return serve(args.serve)
    for variant in args.variants:
        backend, _, fmt = variant.partition(":")
        if backend not in BACKENDS or fmt not in FORMATS:
            parser.error(f"variant {variant!r}: backend:format, backend in {BACKENDS}, format in {FORMATS}")
    if args.ore and args.ore_from:
        parser.error("--ore runs ORE again; --ore-from reuses earlier runs: give one")
    if len(set(args.variants)) != len(args.variants) or len(set(args.seeds)) != len(args.seeds):
        parser.error("duplicate variants or seeds")
    if any(n < 128 or n & (n - 1) for n in args.paths) or min(args.seeds) < 0:
        parser.error("counts are powers of two >= 128 (ES at 99% needs a tail observation); seeds non-negative")
    if min(args.repeats + 1, args.batch_size, args.cpu_devices) < 1 or not args.timeout > 0:
        parser.error("--repeats >= 0, --batch-size, --cpu-devices and --timeout positive")
    if not (args.ore or args.ore_from or CPU_FLOAT64 in args.variants):
        parser.error(f"no oracle: give --ore, --ore-from or the {CPU_FLOAT64} variant")
    args.out = (args.out or default_out("comparison")).resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    # This process builds requests and reads results; its JAX stays on the CPU, set for it alone (not
    # through the environment, which the API and its worker inherit, so they still see accelerators).
    from engine.api.app import keep_jax_on_the_cpu
    keep_jax_on_the_cpu()
    if args.api:
        points = collect(args, args.api.rstrip("/"))
    else:
        with local_api(args.out, (args.queue or args.out / "jobs.sqlite3").resolve(), args.cpu_devices, 600) as url:
            points = collect(args, url)
    rows = write_report(args.out, points, args)
    print(f"Benchmark report: {args.out / 'report.md'}", flush=True)
    wrong_gpu = args.expected_gpu and any(
        args.expected_gpu.lower() not in " ".join(r["devices"] or []).lower()
        for r in rows if r["variant"].startswith("gpu:"))
    # A low precision's miss is a result; a float64 run that does not match ORE is a defect, and so
    # is a comparison that did not finish or a run that did not run.
    failed = any(p.get("error") or any(r["status"] != "done" for r in p["status"]["runs"]) for p in points)
    float64_miss = any(r["variant"].endswith(":float64") and r[ORE] and r[ORE]["passes"] is False for r in rows)
    return int(bool(failed or float64_miss or wrong_gpu))


if __name__ == "__main__":
    sys.exit(main())
