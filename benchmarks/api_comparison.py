"""End-to-end /runs timings: submit, wait, retrieve numerical outputs, stop.

The production HTTP API and SQLite queue are used for JAX and a benchmark-only
ORE CPU worker. Service startup is outside the timer; the first job, including
its initialization/compilation, is separate from repeated fresh submissions.
"""
import contextlib
from collections import Counter
import dataclasses
import json
import math
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time
import zipfile

from demos.benchmark_reporting import atomic_json, launch_worker, named_errors, read_json


def wire(value):
    """Dataclass inputs as API JSON, without deepcopying ORE's SWIG objects."""
    import numpy as np
    import ORE

    if isinstance(value, ORE.Date):
        return value.ISO()
    if isinstance(value, ORE.Period):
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


def request_body(campaign, paths, seed, label, output):
    """The run request of one seed, identical for both engines but its precision, built outside
    the API timer: a market-risk workload's (`market_risk_body`) or an exposure workload's
    (`exposure_body`)."""
    from engine.api.requests import PrecisionSchema, RunRequestSchema
    from engine.precision import Precision

    precision = Precision() if label == "float64" else next(c.precision for c in campaign.cases if c.label == label)
    trades = []
    for trade in campaign.trades:
        body = wire(trade)
        body.pop("evaluation_date")
        body["trade_type"] = trade.product
        trades.append(body)
    body = {"market": wire(campaign.market), "portfolio": trades,
            **(market_risk_body if campaign.kind == "market_risk" else exposure_body)(campaign, paths, seed, output)}
    body["config"].update(pricing=wire(campaign.pricing),
                          precision=PrecisionSchema.from_dataclass(precision).model_dump(mode="json"))
    schema = RunRequestSchema.model_validate(body)
    schema.check()
    return schema.model_dump(mode="json")


def exposure_body(campaign, paths, seed, output):
    """The exposure analytic of the campaign's simulation at `paths` paths from `seed`: its models,
    dates and PFE quantile, no cube in the result (ORE's run writes none either)."""
    simulation = campaign.scenarios(paths, seed)
    models = {currency: {"model": "LGM", **wire(model)} for currency, model in simulation.ir.items()}
    return {"analytics": ["exposure"], "outputs": {"npv_cube": "none"},
            "config": {"models": {"ir": models, "bootstrap_tolerance": simulation.bootstrap_tolerance},
                       "simulation": {"dates": [d.ISO() for d in simulation.dates], "samples": simulation.samples,
                                      "seed": simulation.seed, "curve_tenors": list(simulation.curve_tenors),
                                      "swaption_vol_decay": simulation.swaption_vol_decay},
                       "exposure": {"pfe_quantiles": list(campaign.pfe_quantiles)}}}


def market_risk_body(campaign, paths, seed, output):
    """Identical synthetic histories for both engines.

    history[i+h] - history[i] represents each existing campaign's Sobol shock.
    ORE's native HISTSIM_VAR and the public JAX API can both consume this history.
    These are synthetic research inputs, not observed historical market data.
    """
    import numpy as np

    factors = campaign.scenarios(paths, seed)
    shifts = np.asarray(factors.shifts)
    horizon = campaign.horizon_days
    levels = np.empty((paths + horizon, shifts.shape[1]))
    levels[:horizon] = np.concatenate([np.asarray(c.rates) for c in factors.factors.curves])
    for i, shift in enumerate(shifts):
        levels[i + horizon] = levels[i] + shift
    return {"analytics": ["market_risk"], "outputs": {"pnl": output},
            "config": {"market_risk": {"quantiles": list(campaign.quantiles), "batch_size": campaign.batch_size,
                                       "scenarios": {"source": "historical", "history": levels.tolist(),
                                                     "factors": factors.factors.labels(), "horizon_days": horizon}}}}


#: The exposure profiles a snapshot keeps, by their names in a snapshot (`PortfolioCampaign.snapshot`)
#: and in a result's `ExposureProfileSchema`.
PROFILES = {"EPE": "epe", "ENE": "ene", "EE_B": "ee_b", "EEE_B": "eee_b", "EPE_B": "epe_b", "EEPE_B": "eepe_b"}


def snapshot(document, pnl):
    """A result's numerical outputs by name: a market-risk result's P&L (`pnl`, the array it
    carries by reference or inline) and VaR/ES, or an exposure result's profiles, the netting
    set's and each trade's."""
    import numpy as np

    if "exposure" in document["analytics"]:
        scopes = [("netting_set", document["exposure"]["netting_set"])] + [
            (f"trades/{t['trade_id']}", t["exposure"]) for t in document["trades"]]
        out = {}
        for scope, profile in scopes:
            out.update({f"{scope}/{name}": np.asarray(profile[key], dtype=np.float64) for name, key in PROFILES.items()})
            out.update({f"{scope}/{name}": np.asarray(values, dtype=np.float64) for name, values in profile["pfe"].items()})
        if any(not np.all(np.isfinite(v)) for v in out.values()):
            raise ValueError("non-finite numerical output")
        return out

    risk = document["market_risk"]
    ids = [t["trade_id"] for t in risk["trades"]]
    if risk["pnl"]["items"]["ids"] != ids or pnl.shape != (risk["num_scenarios"], len(ids)):
        raise ValueError("P&L shape or trade order differs from the result")
    base = np.asarray([t["base_npv"] for t in risk["trades"]])
    out = {"portfolio/PnL": pnl.sum(axis=1), "portfolio/base_PV": np.asarray(risk["base_npv"]),
           "portfolio/scenario_PV": pnl.sum(axis=1) + risk["base_npv"]}
    for i, trade in enumerate(ids):
        out.update({f"trades/{trade}/PnL": pnl[:, i], f"trades/{trade}/base_PV": base[i],
                    f"trades/{trade}/scenario_PV": base[i] + pnl[:, i]})
    out.update({f"portfolio/{k}": np.asarray(v) for k, v in risk["risk"].items()
                if k.startswith(("VaR_", "ES_")) and k.count("_") == 1})
    if any(not np.all(np.isfinite(v)) for v in out.values()):
        raise ValueError("non-finite numerical output")
    return out


def timed_request(client, body, timeout):
    """One clock around POST, long polling, JSON decoding and required artifact downloads."""
    import numpy as np
    from engine.api.artifacts import read_array

    start = time.perf_counter()
    deadline = time.monotonic() + timeout

    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("API job/result retrieval timed out")
        return left

    response = client.post("/runs", json=body, timeout=remaining())
    response.raise_for_status()
    run_id = response.json()["run_id"]
    while True:
        response = client.get(f"/runs/{run_id}", params={"wait": min(30, remaining())}, timeout=remaining())
        response.raise_for_status()
        status = response.json()
        if status["status"] not in ("pending", "running"):
            break
    if status["status"] != "done":
        raise RuntimeError(f"API job {run_id} {status['status']}: {status.get('error')}")
    document = status["result"]

    def fetch(url):
        response = client.get(url, timeout=remaining())
        response.raise_for_status()
        return response.content

    pnl = None
    if "market_risk" in document["analytics"]:
        array = document["market_risk"]["pnl"]
        pnl = read_array(array, fetch) if array["form"] == "artifact" else np.asarray(array["values"], dtype=np.float64)
    elapsed = time.perf_counter() - start
    # Snapshot persistence and accuracy checks are outside the API stopwatch.
    return elapsed, run_id, document, pnl


@contextlib.contextmanager
def service(command, env, log_path):
    """Own the process tree, including Windows venv launchers, on success and failure."""
    from demos.worker_process import WindowsJob

    job = WindowsJob() if os.name == "nt" else None
    with log_path.open("w", encoding="utf-8") as log:
        process = None
        try:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=0x00000004 | subprocess.CREATE_NO_WINDOW
                                       if job else 0, start_new_session=job is None)
            if job:
                job.attach(process)
                job.resume(process)
            yield process
        finally:
            if job:
                job.close()
            elif process is not None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            if process is not None:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    if os.name != "nt":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                    process.wait()


def server(directory):
    """Bind a private loopback port without a find-free-port race."""
    import uvicorn

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    atomic_json(directory / "address.json", {"url": f"http://127.0.0.1:{sock.getsockname()[1]}"})
    try:
        uvicorn.Server(uvicorn.Config("engine.api.app:app", log_level="warning")).run(sockets=[sock])
    finally:
        sock.close()


def wait_ready(client, process, timeout):
    import httpx

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"API server exited {process.returncode}; see server.log")
        try:
            response = client.get("/health", timeout=1)
            if response.status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(.05)
    raise TimeoutError("API server startup timed out; see server.log")


def worker(point, directory):
    import httpx
    import numpy as np

    # The measuring client generates common inputs on CPU; accelerators belong to
    # its separate engine worker. Settings are set before importing engine/JAX.
    os.environ["JAX_PLATFORMS"] = "cpu"
    from benchmarks.comparison import BACKENDS
    from engine.api.worker import cpu_devices_environment, deterministic_kernels_environment, gemm_environment
    from engine.api.job_queue import JobQueue
    from tests.support.precision_campaigns import COMPARISON_CAMPAIGNS

    campaign = COMPARISON_CAMPAIGNS[point["campaign"]]()
    if campaign.kind == "market_risk":
        campaign = dataclasses.replace(campaign, batch_size=point["batch_size"])
    label = "float64" if point["implementation"] == "ore" else point["label"]
    bodies = {str(seed): request_body(campaign, point["paths"], seed, label, point["output"])
              for seed in point["seeds"]}
    atomic_json(directory / "requests.json", bodies)
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_RISK_WORKER="external",
               JAX_RISK_JOB_QUEUE=str(directory / "jobs.sqlite"),
               JAX_RISK_WORKER_LOCK=str(directory / "worker.lock"),
               JAX_ENABLE_COMPILATION_CACHE="false", JAX_COMPILATION_CACHE_DIR="",
               XLA_PYTHON_CLIENT_PREALLOCATE="false")
    # Profiling inherited from a shell would change user-visible elapsed time.
    for name in ("JAX_RISK_PROFILE_DIR", "JAX_RISK_PROFILE_PHASE", "JAX_DEFAULT_DEVICE"):
        env.pop(name, None)
    engine_env = dict(env, JAX_PLATFORMS=BACKENDS[point["backend"]])
    if point["backend"] == "cpu" and point["implementation"] == "jax":
        engine_env.update(cpu_devices_environment(point["cpu_devices"], engine_env))
    engine_env.update(deterministic_kernels_environment(engine_env))
    if point["backend"] == "gpu" and point["gemm"] != "auto":
        engine_env.update(gemm_environment(point["gemm"], engine_env))
    command = [sys.executable, "-m", "benchmarks.api_worker", "--implementation", point["implementation"],
               "--backend", point["backend"], "--queue", env["JAX_RISK_JOB_QUEUE"],
               "--lock", env["JAX_RISK_WORKER_LOCK"], "--metadata", str(directory / "environment.json"),
               "--parent-pid", str(os.getpid())]
    if point["implementation"] == "ore":
        command += ["--ore-threads", str(point["ore_threads"])]
    if point.get("expected_gpu"):
        command += ["--expected-gpu", point["expected_gpu"]]
    with service([sys.executable, "-m", "benchmarks.api_comparison", "--serve", str(directory)],
                 env, directory / "server.log") as api, service(command, engine_env, directory / "engine.log") as engine:
        deadline = time.monotonic() + point["timeout"]
        address, metadata = directory / "address.json", directory / "environment.json"
        while not address.exists() or not metadata.exists():
            if metadata.exists() and read_json(metadata)["status"] == "unmeasured":
                atomic_json(directory / "result.json", {**point, **read_json(metadata)})
                return 0
            if api.poll() is not None or engine.poll() is not None:
                raise RuntimeError("API or engine startup failed; see server.log and engine.log")
            if time.monotonic() >= deadline:
                raise TimeoutError("service startup timed out")
            time.sleep(.05)
        environment = read_json(metadata)
        if environment["status"] != "ok":
            atomic_json(directory / "result.json", {**point, **environment})
            return 0
        with httpx.Client(base_url=read_json(address)["url"], trust_env=False) as client:
            wait_ready(client, api, point["timeout"])
            samples = []
            queue = JobQueue(env["JAX_RISK_JOB_QUEUE"])
            try:
                # The engine's first request compiles: the same workload as the repeats, with no
                # warm-up pricing job and no idempotency key that could return cached results.
                # ORE has nothing to compile, and a large book takes it hours: repeats alone.
                plan = [(point["seeds"][0], "first")] if point["implementation"] == "jax" else []
                plan += [(seed, "repeat") for seed in point["seeds"] for _ in range(point["repeats"])]
                for index, (seed, phase) in enumerate(plan):
                    elapsed, run_id, document, pnl = timed_request(client, bodies[str(seed)], point["timeout"])
                    precision = document[document["analytics"][0]].get("precision")
                    if point["implementation"] == "jax" and (precision is None or precision["backend"] != point["backend"]):
                        raise ValueError("result did not execute on the requested backend")
                    if point["implementation"] == "ore" and document.get("benchmark_implementation") != "ore":
                        raise ValueError("result did not execute with ORE")
                    values = {**snapshot(document, pnl), **inputs(campaign, bodies[str(seed)])}
                    filename = f"sample-{index}.npz"
                    np.savez_compressed(directory / filename, **values)
                    job = queue.get(run_id)
                    samples.append({"seed": seed, "phase": phase, "seconds": elapsed, "run_id": run_id,
                                    "snapshot": filename, "compiles": job.compiles,
                                    "submitted": job.submitted, "started": job.started, "finished": job.finished,
                                    "products": precision["products"] if precision else {},
                                    "execution_devices": precision["devices"] if precision else environment["devices"],
                                    "realized": precision["realized"] if precision else {},
                                    "ore_app_runs": document.get("benchmark_ore_app_runs"),
                                    "warnings": document.get("warnings", [])})
                    atomic_json(directory / "result.json", {**point, "status": "ok", "environment": environment,
                                                             "samples": samples})
                    print(f"{point['implementation']}/{point['backend']} {phase} seed={seed}: {elapsed:.3f}s", flush=True)
            finally:
                queue.close()
    return 0


def inputs(campaign, body):
    """What both engines' outputs of one request are drawn from (a snapshot's `inputs/`): a
    market-risk workload's shifts, or an exposure workload's seed, paths and dates (both engines
    draw their own paths from them: X-1)."""
    import numpy as np
    import ORE

    if campaign.kind == "market_risk":
        history = np.asarray(body["config"]["market_risk"]["scenarios"]["history"])
        horizon = campaign.horizon_days
        return {"inputs/shifts": history[horizon:] - history[:-horizon]}
    simulation = body["config"]["simulation"]
    return {"inputs/simulation": np.asarray([simulation["seed"], simulation["samples"],
                                             *(ORE.DateParser.parseISO(d).serialNumber() for d in simulation["dates"])],
                                            dtype=np.int64)}


def collect(args):
    from benchmarks.comparison import ORE, unsupported
    from tests.support.precision_campaigns import COMPARISON_CAMPAIGNS

    directory = args.out.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError(f"output directory must be empty: {directory}")
    requests = []
    for campaign in args.workloads:
        kind = COMPARISON_CAMPAIGNS[campaign]().kind
        for count in sorted(args.paths):
            for backend in args.backends:
                if backend == ORE:
                    requests.append({"campaign": campaign, "kind": kind, "backend": "cpu", "implementation": "ore",
                                     "label": "ore:float64", "paths": count, "directory": f"{campaign}/ore/{count}"})
                    continue
                requests += [{"campaign": campaign, "kind": kind, "backend": backend, "implementation": "jax",
                              "label": name, "paths": count, "directory": f"{campaign}/{backend}/{name}/{count}"}
                             for name in args.formats]
    for point in requests:
        point.update(seeds=args.seeds, repeats=args.repeats, output=args.output, timeout=args.timeout,
                     gemm=args.gemm, expected_gpu=args.expected_gpu, batch_size=args.batch_size,
                     ore_threads=args.ore_threads, cpu_devices=args.cpu_devices)
    atomic_json(directory / "manifest.json", {"schema_version": 2, "transport": "api", "requests": requests})
    for point in requests:
        destination = directory / point["directory"]
        reason = unsupported(point["backend"], point["label"])
        if reason:
            atomic_json(destination / "result.json", {**point, "status": "unsupported", "reason": reason})
            continue
        print(f"Measuring API {point['directory']}", flush=True)
        code = launch_worker([sys.executable, "-m", "benchmarks.api_comparison", "--worker", json.dumps(point),
                              "--out", str(destination)], destination, args.timeout)
        if code or not (destination / "result.json").exists():
            partial = read_json(destination / "result.json") if (destination / "result.json").exists() else point
            atomic_json(destination / "result.json", {**partial, "status": "failed", "reason": f"worker exit {code}; see worker.log"})
        write_report(directory, load_points([directory]), args.rtol, args.atol)


def load_points(directories):
    points, keys = [], set()
    for directory in map(Path, directories):
        manifest = read_json(directory / "manifest.json")
        if manifest.get("schema_version") != 2 or manifest.get("transport") != "api":
            raise ValueError("API reports require API collections; use --transport direct for old collections")
        for request in manifest["requests"]:
            key = tuple(request[k] for k in ("campaign", "implementation", "backend", "label", "paths"))
            if key in keys:
                raise ValueError(f"duplicate comparison point: {key}")
            keys.add(key)
            root = (directory / request["directory"]).resolve()
            if not root.is_relative_to(directory.resolve()):
                raise ValueError("point directory escapes collection")
            point = read_json(root / "result.json") if (root / "result.json").exists() else {**request, "status": "failed", "reason": "missing result"}
            if any(point.get(k) != v for k, v in request.items()):
                raise ValueError("result does not match manifest")
            point["root"] = str(root)
            points.append(point)
    # An ORE baseline is reused across engine versions (`compare`); the engine's own rows are read
    # against each other, so they come from one.
    for key in ("engine", "tool_digest"):
        if len({p["environment"]["environment"][key] for p in points
                if p["implementation"] == "jax" and p["status"] == "ok"}) > 1:
            raise ValueError(f"the engine's points were measured on different source trees: {key} differs")
    return points


#: What an ORE result depends on besides its request: ORE. The engine's own version does not move it,
#: so a baseline that took hours is measured once and joined (`--merge`) to later engine runs.
ORE_PACKAGE = "open-source-risk-engine"


def compare(reference, candidate, rtol, atol):
    """Match every repeat to the ORE result with the same seed, never just summary means: each
    sample's named errors and the paths of the two snapshots."""
    if reference["seeds"] != candidate["seeds"] or reference["output"] != candidate["output"]:
        raise ValueError("seeds or output requirements differ")
    versions = [p["environment"]["environment"]["versions"][ORE_PACKAGE] for p in (reference, candidate)]
    if versions[0] != versions[1]:
        raise ValueError(f"ORE versions differ: {versions}")
    a = read_json(Path(reference["root"]) / "requests.json")
    b = read_json(Path(candidate["root"]) / "requests.json")
    for seed in a:
        # Precision is the experimental variable and the batch size moves no result. All financial
        # inputs and required outputs must match; no setting is silently dropped by the ORE adapter.
        left, right = a[seed], b[seed]
        for body in (left, right):
            body["config"].pop("precision")
            if body["config"].get("market_risk"):
                body["config"]["market_risk"].pop("batch_size")
        if left != right:
            raise ValueError("API workloads differ")
    refs = {s["seed"]: s for s in reference["samples"] if s["phase"] == "repeat"}
    checks = []
    for sample in candidate["samples"]:
        def path(point, filename):
            result = (Path(point["root"]) / filename).resolve()
            if not result.is_relative_to(Path(point["root"]).resolve()):
                raise ValueError("snapshot escapes point directory")
            return result
        pair = path(reference, refs[sample["seed"]]["snapshot"]), path(candidate, sample["snapshot"])
        checks.append((named_errors(*pair, rtol, atol), *pair))
    return checks


def risk_figures(names):
    """The headline figures among a snapshot's names: the portfolio's VaR and ES, or the netting
    set's exposure profiles."""
    return [n for n in names if n.startswith(("portfolio/VaR_", "portfolio/ES_", "netting_set/"))]


def detail_figures(names):
    """The figures behind them: the portfolio's P&L per scenario, or every trade's profiles."""
    return [n for n in names if n == "portfolio/PnL" or n.startswith("trades/")]


def basel(pairs):
    """Decision A-11's standard for the market-risk figures, on `(ORE snapshot, candidate snapshot)`
    per seed: the P&L attribution test's green zone between the two portfolio P&Ls at every seed,
    and the largest root mean square VaR or ES error as a share of the figure's sampling error (its
    spread over ORE's seeds; None below three). `passes` is None where the share is."""
    import numpy as np
    from scipy import stats
    from tests.support.precision_evidence import Standard

    standard, spearman, ks, figures = Standard.load(), [], [], {}
    for reference, candidate in pairs:
        with np.load(reference, allow_pickle=False) as a, np.load(candidate, allow_pickle=False) as b:
            x, y = a["portfolio/PnL"], b["portfolio/PnL"]
            spearman.append(float(stats.spearmanr(x, y).statistic))
            ks.append(float(stats.ks_2samp(x, y).statistic))
            for name in risk_figures(a.files):
                figures.setdefault(name, []).append((float(a[name]), float(b[name])))
    share = None
    if len(pairs) >= 3:
        values = np.asarray(list(figures.values()))                   # [figures, seeds, (ORE, candidate)]
        error = np.sqrt(np.mean((values[..., 1] - values[..., 0]) ** 2, axis=-1))
        spread = np.std(values[..., 0], axis=-1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            share = float(np.max(np.where(error == 0.0, 0.0, error / spread), initial=0.0))
        share = share if math.isfinite(share) else None
    green = standard.green(spearman, ks)
    return {"spearman": min(spearman), "kolmogorov_smirnov": max(ks), "green": green, "error_share": share,
            "passes": None if share is None else green and share <= standard.statistical}


def accuracy_against(reference, point, rtol, atol):
    """One point's accuracy against its reference on the same inputs (`compare`): the errors of
    every output, the largest of the headline figures (`risk_figures`) and of those behind them
    (`detail_figures`) relative to the figure, whether every output matches within the tolerance
    (what a float64 run must do against ORE's market risk) and, for market risk, Basel's standard
    (what a lower precision is read by)."""
    checks = compare(reference, point, rtol, atol)
    errors = [errors for errors, _, _ in checks]

    def largest(names):
        values = [e[n].get("relative_error") for e in errors for n in names]
        return None if any(v is None for v in values) else max(values, default=None)

    by_seed = {sample["seed"]: pair for sample, (_, *pair) in zip(point["samples"], checks)}
    finite = all("max_absolute_error" in row for e in errors for row in e.values())
    return {"checks": errors, "risk_error": largest(risk_figures(errors[0])),
            "pnl_error": largest(detail_figures(errors[0])),
            "accuracy": "PASS" if all(row["status"] == "PASS" for e in errors for row in e.values()) else "FAIL",
            "basel": basel(list(by_seed.values())) if finite and point["kind"] == "market_risk" else None}


def ore_difference(reference, point):
    """An exposure point's largest netting-set EPE difference from ORE's over the seeds, as a share
    of ORE's largest EPE: both engines draw their own paths (X-1), so a sampling difference, which
    shrinks as the paths grow, not an accuracy (the engine's float64 row is the reference of that)."""
    import numpy as np

    refs = {s["seed"]: s for s in reference["samples"] if s["phase"] == "repeat"}
    worst = 0.0
    for sample in point["samples"]:
        with np.load(Path(reference["root"]) / refs[sample["seed"]]["snapshot"]) as a, \
                np.load(Path(point["root"]) / sample["snapshot"]) as b:
            ore, ours = a["netting_set/EPE"], b["netting_set/EPE"]
            worst = max(worst, float(np.max(np.abs(ours - ore)) / np.max(np.abs(ore))))
    return worst


def write_report(directory, points, rtol, atol):
    """`comparison.json` and `report.md` of the collection. A market-risk point's accuracy is read
    against ORE's result on the same scenarios. An exposure point's is read against the engine's own
    float64 CPU run on the same paths, ORE drawing paths of its own (X-1): beside it the largest
    netting-set EPE difference from ORE (`ore_difference`)."""
    ore_rows = {(p["campaign"], p["paths"]): p for p in points if p["implementation"] == "ore" and p["status"] == "ok"}
    float64_rows = {(p["campaign"], p["paths"]): p for p in points
                    if p["implementation"] == "jax" and p["backend"] == "cpu" and p["label"] == "float64"
                    and p["status"] == "ok"}
    rows = []
    for point in points:
        row = {k: point[k] for k in ("campaign", "implementation", "backend", "label", "paths", "status")}
        row["ore_threads"] = point.get("ore_threads")
        row.update(accuracy="unmeasured", ore_speedup=None, reason=point.get("reason"))
        if point["status"] == "ok":
            samples = point["samples"]
            first = [s["seconds"] for s in samples if s["phase"] == "first"]
            warm = [s["seconds"] for s in samples if s["phase"] == "repeat"]
            seed_counts = Counter(s["seed"] for s in samples if s["phase"] == "repeat")
            if (len(first) != (point["implementation"] == "jax")
                    or seed_counts != {seed: point["repeats"] for seed in point["seeds"]}
                    or len({s["run_id"] for s in samples}) != len(samples)
                    or any(not math.isfinite(s["seconds"]) or s["seconds"] <= 0 for s in samples)):
                row.update(status="failed", reason="incomplete measurements or reused run ids")
            else:
                row.update(first_seconds=first[0] if first else None, repeat_median_seconds=statistics.median(warm),
                           repeat_min_seconds=min(warm), repeat_max_seconds=max(warm),
                           warm_compiles=sum(s["compiles"] or 0 for s in samples if s["phase"] == "repeat"),
                           products=samples[-1].get("products") or {})
                key = (point["campaign"], point["paths"])
                ore = ore_rows.get(key)
                reference = ore if point["kind"] == "market_risk" else float64_rows.get(key)
                try:
                    if reference is point:
                        row["accuracy"] = "reference"
                    elif point["implementation"] == "ore":
                        row["accuracy"] = "own paths (X-1)"
                    elif reference is not None:
                        row.update(accuracy_against(reference, point, rtol, atol))
                    if ore is not None:
                        ore_times = [s["seconds"] for s in ore["samples"] if s["phase"] == "repeat"]
                        row["ore_speedup"] = statistics.median(ore_times) / row["repeat_median_seconds"]
                        if point["kind"] == "exposure":
                            row["ore_difference"] = ore_difference(ore, point)
                except (ValueError, KeyError, OSError, zipfile.BadZipFile, EOFError) as exc:
                    row["reason"] = str(exc)
        rows.append(row)
    data = {"schema_version": 2, "transport": "api", "tolerances": {"rtol": rtol, "atol": atol},
            "points": points, "comparisons": rows}
    atomic_json(directory / "comparison.json", data)
    lines = ["# API comparison: ORE and JAX", "",
             "Client wall time from POST /runs through completed numerical results, including P&L artifact downloads.",
             "Exposure workloads: the exposure analytic through the same API, ORE's EXPOSURE and PFE analytics on its own Sobol paths (X-1), the engine's cube not returned (ORE writes none either).",
             "Both use the production HTTP API and durable queue. ORE uses a benchmark-only CPU worker and RiskStatistics on its trade P&L. Each scenario is valued once; ORE uses disjoint batches of at most 4096 scenarios to fit its historical calendar, with all batch setup inside the timer.",
             "Service/hardware discovery and common synthetic-history preparation are outside the timer. The engine's first job includes lazy initialization and compilation; repeats are new jobs on the same worker. ORE compiles nothing and has no first job.",
             "Synthetic histories express the existing campaign's Sobol shocks; these are not observed market histories. JAX also computes its usual uncertainty diagnostics; the ORE adapter returns VaR/ES without those diagnostics.",
             "ORE runs on a CPU, its trades split over the threads shown. Every other row but float64 is float32 throughout, pricing's matrix products in the named format, which the device ran natively or emulated as shown.", "",
             "Speedup = median ORE API time / median candidate API time at the same scenario count, shown whatever the accuracy beside it. It is not an equal-accuracy or ORE GPU comparison.",
             "Headline and detail errors: the largest over seeds, figures and entries, as a share of the figure's largest reference value. Market risk: VaR/ES and the portfolio P&L against ORE on the same scenarios. Exposure: the netting set's profiles and every trade's against the engine's float64 CPU run on the same paths.",
             "EPE vs ORE (exposure): the largest netting-set EPE difference from ORE's, as a share of ORE's largest EPE; both draw their own paths, so a sampling difference that shrinks with the paths.",
             f"Matches: every output within rtol {rtol:g}, atol {atol:g} of the reference; a float64 market-risk run must match ORE.",
             "Basel (decision A-11): the P&L attribution test green against ORE at every seed, and the VaR/ES errors at most 1% of the figures' sampling error. The second needs three seeds.", "",
             "| Workload | Implementation / device / format | Threads or products | Scenarios or paths | Status | First job s | Repeat median s | ORE speedup | Headline error | Detail error | EPE vs ORE | Matches | Basel |",
             "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for row in rows:
        def number(key, form=".4f"):
            value = row.get(key)
            return f"{value:{form}}" if value is not None else "—"

        standard = row.get("basel")
        label = "—" if standard is None else (
            f"{'green' if standard['green'] else 'not green'}, "
            + (f"{standard['error_share']:.2%} of sampling error: {'PASS' if standard['passes'] else 'FAIL'}"
               if standard["error_share"] is not None else "sampling error not measured"))
        products = f"{row['ore_threads']} threads" if row["implementation"] == "ore" else ", ".join(sorted({f"{k} {v}" for k, v in (row.get("products") or {}).items()})) or "—"
        lines.append(f"| {row['campaign']} | {row['implementation']} / {row['backend']} / {row['label']} | {products} | {row['paths']} | {row['status']} | {number('first_seconds')} | {number('repeat_median_seconds')} | {number('ore_speedup')} | {number('risk_error', '.2e')} | {number('pnl_error', '.2e')} | {number('ore_difference', '.2e')} | {row['accuracy']} | {label} |")
        if row.get("reason"):
            lines += ["", f"{row['campaign']} / {row['implementation']} / {row['label']}: {row['reason']}", ""]
    lines += ["", "Raw request timings, job ids, compilation counts, hardware/library metadata, numerical checks and snapshot paths: [comparison.json](comparison.json).", ""]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return data


def run(args):
    if not args.merge:
        collect(args)
    points = load_points(args.merge or [args.out])
    args.out.mkdir(parents=True, exist_ok=True)
    data = write_report(args.out, points, args.rtol, args.atol)
    print(f"API comparison report: {args.out / 'report.md'}", flush=True)
    # A low precision's miss is a result. A float64 run that does not match ORE is a defect, and so is
    # a failed or unmeasured point; without any ORE row (a collection to merge later) nothing is compared.
    with_ore = any(r["implementation"] == "ore" for r in data["comparisons"])
    return int(any(r["status"] == "failed"
                   or (r["status"] == "ok" and with_ore and r["accuracy"] == "unmeasured")
                   or (r["label"] == "float64" and r["accuracy"] == "FAIL") for r in data["comparisons"]))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", type=Path)
    parser.add_argument("--worker")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.serve:
        server(args.serve)
    elif args.worker:
        raise SystemExit(worker(json.loads(args.worker), args.out.resolve()))
    else:
        parser.error("use python -m benchmarks.comparison")
