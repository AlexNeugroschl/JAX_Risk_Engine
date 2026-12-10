"""
The golden snapshot: every output array of a fixed list of run-API jobs, saved, and two
snapshots compared within a margin. It answers "did this change move any engine number?"
where the ORE parity suites answer "is each number ORE's?": take one snapshot before the
change and one after, then compare them.

    python -m benchmarks.snapshot take [--greeks] [--jobs NAME,...] [--out DIR] [--tree PATH]
    python -m benchmarks.snapshot compare REFERENCE CANDIDATE
    python -m benchmarks.snapshot list [--greeks]

**take** runs each job through the public run API only (`engine.run.run` on a `RunRequest`), on
the shared portfolio and market (`tests/support/portfolio.py`), and saves every numeric array of
its result under a stable key (`<job>/<section>/<field>/...`; the request, warnings and
precision reports are left out) to `snapshot.npz`, with `manifest.json`: the tree, its commit and
whether it was dirty, the `engine` package imported, the jobs, the array count and each job's
time. `--out` defaults to a fresh directory under `output/snapshot/` (gitignored). The jobs
(`jobs()`; `list` prints them):

    npv64 npv32               today's values, the shared portfolio, ORE's engines; float64, float32
    exp64 exp32 expbf16       the exposure cube, LGM calibrated to a basket: float64, float32, and
                              bfloat16 pricing compute under emulation
    exphw expjam              the cube on Hull-White; and with the Jamshidian European engine
    mr64 mr32 mrbf16          market risk, Monte Carlo scenarios, calibrated options recalibrated in
                              every scenario, with the short and the cash-settled American
    mr64fixed                 the same on fixed (uncalibrated) LGM engines
    cal64 cal32               the cross-asset model's calibration alone
    with --greeks:
    bump64 bump32 ad64 ad32   bump and AD Greeks on ORE's engines (n_per_std 30, std_devs 5)
    bump64fast ad64fast       on the small grid the tests use (n_per_std 12, std_devs 4)
    bump64jam ad64jam         with the Jamshidian European engine

The Jamshidian jobs leave out `european-receiver-otm-cash`: the engine refuses a floating
spread under Jamshidian. The Greeks are the slow part (per-bump Bermudan recalibration) and
take ~10 GB, hence `--greeks`.

**compare** judges each array of CANDIDATE against REFERENCE (a snapshot directory or its
`.npz`): float64 within 1e-10, float32 and narrower within 1e-4, of the reference array's
scale (its largest absolute value); a Greek (`<job>/portfolio/greeks/<trade>/...`) of its trade's
value today (`<job>/portfolio/base_npv_per_trade`) instead; integers exactly. A shape, dtype or
NaN pattern that differs is outside. It prints one line per array (identical, within margin
or outside margin, with the largest difference over the scale) and the job (group) of every
array outside. Exit 0: every array within the margin; 1: any outside; 2: the key sets differ.
Bit-identity is not the criterion; correct within the margin is.

**--tree PATH** snapshots another checkout with this tool's job list: a fresh process with PATH
first on `sys.path` (and as its working directory) imports `engine` and `tests.support` from
there, records which `engine` it imported, and refuses to run if that is not under PATH (the
editable install would otherwise supply this checkout's). For the code before a change:

    git worktree add --detach <dir> HEAD
    python -m benchmarks.snapshot take --tree <dir> --out output/snapshot/before
    python -m benchmarks.snapshot take --out output/snapshot/after
    python -m benchmarks.snapshot compare output/snapshot/before output/snapshot/after
    git worktree remove <dir>

On Windows the worktree's paths can exceed 260 characters: create it with `git -c
core.longpaths=true worktree add --detach <dir> HEAD`, and if `git worktree remove` cannot
delete it, `Remove-Item -LiteralPath "\\\\?\\<absolute dir>" -Recurse -Force` then `git worktree
prune`. Take a snapshot before editing, or from such a worktree: modules imported late would
otherwise be read mid-edit.

The persistent compilation cache is the tests' (`.jax_cache/` at this checkout's root unless
`JAX_COMPILATION_CACHE_DIR` names another), shared with the `--tree` process; a hit is the
program a fresh compile builds.

**Timings** (Windows, 24-core desktop, CPU, 2026-12-09, `--tree` of a HEAD worktree, the whole
process): without `--greeks` 599 arrays of 13 jobs, 190 s from an empty persistent cache and
178 s warm; with `--greeks` 953 arrays of 21 jobs, 376 s cold and 301 s warm, the process's
working set at ~9.8 GB. Most of it is execution, not compilation: market risk recalibrates every
option in every scenario.

Two snapshots of one tree are identical array for array on one machine. A float64 array can
differ by an ulp between machines, devices or batch shapes; the margin is for that.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
#: The margin of each floating format (see the module docstring); integers compare exactly.
MARGINS = {np.dtype(np.float64): 1e-10}
NARROW_MARGIN = 1e-4
#: Result fields that are not engine numbers: the request (inputs), warnings, precision reports.
SKIPPED_FIELDS = ("request", "engine", "numerics", "nonfinite", "warnings", "precision")
_GREEK = re.compile(r"^(?P<job>[^/]+)/portfolio/greeks/(?P<trade>\d+)/")
#: The worker's exit code when PATH's checkout does not provide `engine`.
REFUSED = 3


# --- the jobs -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Job:
    request: object  # engine.run.RunRequest
    greeks: bool
    description: str


def jobs(greeks: bool = False) -> Dict[str, Job]:
    """The job list (see the module docstring), the Greeks only with `greeks`. Imports the engine
    and the shared portfolio wherever `sys.path` finds them first."""
    import ORE
    from engine.precision import ExecutionPolicy, Precision, StagePrecision
    from engine.risk.market import MonteCarloScenarios, RateRiskFactors
    from engine.run import (
        GreeksConfig, HullWhiteConfig, JamshidianEngineConfig, LgmConfig, LgmSwaptionEngineConfig, MarketRiskConfig,
        ModelsConfig, PricingConfig, RunRequest, RunRequestConfig, SimulationParameters,
    )
    from tests.support import portfolio as shared

    market = shared.market()
    every = shared.trades()
    portfolio = tuple(every.values())
    american = every["american-payer"]
    with_americans = portfolio + (dataclasses.replace(american, trade_id="american-short", long_short="Short"),
                                  dataclasses.replace(american, trade_id="american-cash", settlement="Cash",
                                                      payer=False))
    without_spread = tuple(t for t in portfolio if t.trade_id != "european-receiver-otm-cash")

    basket = dict(calibration_expiries=("1Y", "2Y", "5Y"), calibration_terms=("5Y", "5Y", "5Y"))
    lgm, hull_white = (ModelsConfig(ir={"USD": model(0.03, 0.01, **basket)}) for model in (LgmConfig, HullWhiteConfig))
    simulation = SimulationParameters(dates=tuple(shared.ASOF + ORE.Period(m, ORE.Months) for m in (6, 12, 24, 36)),
                                      samples=64, seed=5)
    factors = RateRiskFactors.from_market(market)
    scenarios = MarketRiskConfig(MonteCarloScenarios(factors, np.eye(factors.size) * 0.002 ** 2, 10, 64, seed=3))
    f32 = Precision(profile="float32")
    bf16 = Precision(profile="float32", pricing=StagePrecision("float32", "bfloat16", "float32"),
                     execution=ExecutionPolicy(mode="allow_emulation"))
    jamshidian = PricingConfig(european="Jamshidian", jamshidian=JamshidianEngineConfig(0.03, 0.01))
    small = LgmSwaptionEngineConfig(n_per_std=12, std_devs=4.0)
    fast = PricingConfig(bermudan=small, american=small)
    fixed = PricingConfig(bermudan=LgmSwaptionEngineConfig(calibration="None"),
                          american=LgmSwaptionEngineConfig(calibration="None"))
    ad = GreeksConfig(method="AD")

    def job(description, analytics, trades=portfolio, greek=False, **config):
        return Job(RunRequest(market, analytics, trades if analytics != ("calibration",) else (),
                              RunRequestConfig(**config)), greek, description)

    out = {
        "npv64": job("today's values, ORE's engines", ("npv",)),
        "npv32": job("today's values, float32", ("npv",), precision=f32),
        "exp64": job("exposure cube, calibrated LGM", ("exposure",), models=lgm, simulation=simulation),
        "exp32": job("exposure cube, float32", ("exposure",), models=lgm, simulation=simulation, precision=f32),
        "expbf16": job("exposure cube, bfloat16 pricing compute (emulated)", ("exposure",), models=lgm,
                       simulation=simulation, precision=bf16),
        "exphw": job("exposure cube, Hull-White", ("exposure",), models=hull_white, simulation=simulation),
        "expjam": job("exposure cube, Jamshidian European", ("exposure",), without_spread, models=lgm,
                      simulation=simulation, pricing=jamshidian),
        "mr64": job("market risk, options recalibrated per scenario", ("market_risk",), with_americans,
                    market_risk=scenarios),
        "mr32": job("market risk, float32", ("market_risk",), with_americans, market_risk=scenarios, precision=f32),
        "mrbf16": job("market risk, bfloat16 pricing compute (emulated)", ("market_risk",), with_americans,
                      market_risk=scenarios, precision=bf16),
        "mr64fixed": job("market risk, fixed (uncalibrated) LGM engines", ("market_risk",), with_americans,
                         market_risk=scenarios, pricing=fixed),
        "cal64": job("calibration of the cross-asset model", ("calibration",), models=lgm),
        "cal32": job("calibration, float32", ("calibration",), models=lgm, precision=f32),
        "bump64": job("bump Greeks, ORE's engines", ("sensitivities",), greek=True),
        "bump32": job("bump Greeks, float32", ("sensitivities",), greek=True, precision=f32),
        "ad64": job("AD Greeks, ORE's engines", ("sensitivities",), greek=True, sensitivity=ad),
        "ad32": job("AD Greeks, float32", ("sensitivities",), greek=True, sensitivity=ad, precision=f32),
        "bump64fast": job("bump Greeks, small grid", ("sensitivities",), greek=True, pricing=fast),
        "ad64fast": job("AD Greeks, small grid", ("sensitivities",), greek=True, pricing=fast, sensitivity=ad),
        "bump64jam": job("bump Greeks, Jamshidian European", ("sensitivities",), without_spread, greek=True,
                         pricing=jamshidian),
        "ad64jam": job("AD Greeks, Jamshidian European", ("sensitivities",), without_spread, greek=True,
                       pricing=jamshidian, sensitivity=ad),
    }
    return {name: j for name, j in out.items() if greeks or not j.greeks}


# --- taking a snapshot -------------------------------------------------------------------------------

def arrays(value, prefix: str) -> Dict[str, np.ndarray]:
    """Every numeric array and number in `value`, keyed by its path (see the module docstring)."""
    out: Dict[str, np.ndarray] = {}
    if value is None or isinstance(value, (str, bytes, bool)):
        return out
    if isinstance(value, (int, float, np.number)):
        out[prefix] = np.asarray(value)
    elif hasattr(value, "shape") and hasattr(value, "dtype"):
        array = np.asarray(value)
        if array.dtype.kind in "biuf":
            out[prefix] = array
        elif array.dtype.kind == "V" or array.dtype.name in ("bfloat16",) or "float8" in array.dtype.name:
            out[prefix] = array.astype(np.float32)  # ml_dtypes formats: .npz cannot name them
    elif isinstance(value, Mapping):
        for key, child in value.items():
            out.update(arrays(child, f"{prefix}/{key}"))
    elif isinstance(value, (list, tuple)):
        if value and all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in value):
            out[prefix] = np.asarray(value)
        else:
            for index, child in enumerate(value):
                out.update(arrays(child, f"{prefix}/{index}"))
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            if field.name not in SKIPPED_FIELDS:
                out.update(arrays(getattr(value, field.name), f"{prefix}/{field.name}"))
    elif hasattr(value, "values") and hasattr(value, "times"):  # a piecewise function of time
        out.update(arrays(value.times, f"{prefix}/times"))
        out.update(arrays(value.values, f"{prefix}/values"))
    return out


def _git(tree: Path, *args) -> str | None:
    try:
        done = subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _configure_cache():
    """The tests' persistent compilation cache (tests/conftest.py), unless the environment names
    another: every program, each cheaper to read back than to compile."""
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(ROOT / ".jax_cache"))
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "0")
    import jax
    jax.config.update("jax_compilation_cache_dir", os.environ["JAX_COMPILATION_CACHE_DIR"])
    jax.config.update("jax_persistent_cache_min_compile_time_secs",
                      float(os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"]))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes",
                      int(os.environ["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"]))


def _write_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def take(names, greeks: bool, out: Path, tree: Path) -> int:
    """Snapshot `names` (all of the list when empty) with whatever `engine` `sys.path` finds first,
    which must come from `tree`. Writes `out/snapshot.npz` and `out/manifest.json`."""
    import importlib.util
    spec = importlib.util.find_spec("engine")  # where it would be imported from, before importing it
    engine_path = Path(spec.origin).resolve().parent if spec and spec.origin else None
    if engine_path is None or not engine_path.is_relative_to(tree.resolve()):
        print(f"snapshot: engine would be imported from {engine_path}, not under {tree.resolve()}", file=sys.stderr)
        return REFUSED
    _configure_cache()
    import engine
    assert Path(engine.__file__).resolve().parent == engine_path, engine.__file__
    import jax
    from engine.run import run
    from tests.support import portfolio as shared
    if not Path(shared.__file__).resolve().is_relative_to(tree.resolve()):
        print(f"snapshot: the shared portfolio came from {shared.__file__}, not under {tree.resolve()}", file=sys.stderr)
        return REFUSED
    listed = jobs(greeks=True)
    unknown = sorted(set(names) - set(listed))
    if unknown:
        print(f"snapshot: unknown jobs {unknown}; `list --greeks` names them", file=sys.stderr)
        return 2
    chosen = list(names) or list(jobs(greeks))
    print(f"engine from {engine_path}", flush=True)
    saved, timings, start = {}, {}, time.perf_counter()
    for name in chosen:
        began = time.perf_counter()
        result = run(listed[name].request)
        found = {}
        for section in ("portfolio", "market_risk", "calibration"):
            found.update(arrays(getattr(result, section), f"{name}/{section}"))
        saved.update(found)
        timings[name] = round(time.perf_counter() - began, 2)
        print(f"{name}: {len(found)} arrays, {timings[name]:.1f} s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "snapshot.npz", **saved)
    status = _git(tree, "status", "--porcelain")
    _write_json(out / "manifest.json", {
        "tool": "benchmarks.snapshot", "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tree": str(tree.resolve()), "commit": _git(tree, "rev-parse", "HEAD"),
        "dirty": None if status is None else bool(status), "engine": str(engine_path),
        "portfolio": str(Path(shared.__file__).resolve()), "jobs": chosen, "greeks": greeks,
        "arrays": len(saved), "timings": timings, "total_seconds": round(time.perf_counter() - start, 2),
        "python": sys.version.split()[0], "jax": jax.__version__, "backend": jax.default_backend(),
        "cache": os.environ["JAX_COMPILATION_CACHE_DIR"]})
    print(f"saved {len(saved)} arrays of {len(chosen)} jobs to {out / 'snapshot.npz'} "
          f"in {time.perf_counter() - start:.1f} s", flush=True)
    return 0


def _take_in(tree: Path, names, greeks: bool, out: Path) -> int:
    """`take` in a fresh process whose `sys.path` starts at `tree` (see the module docstring)."""
    request = json.dumps({"tree": str(tree.resolve()), "jobs": list(names), "greeks": greeks, "out": str(out.resolve())})
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(tree.resolve())] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    environment.setdefault("JAX_COMPILATION_CACHE_DIR", str(ROOT / ".jax_cache"))
    code = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "_worker", request],
                          cwd=tree, env=environment, stdin=subprocess.DEVNULL).returncode
    if code:
        print(f"snapshot: the snapshot of {tree} failed or was refused (exit {code})", file=sys.stderr)
    return code


def _worker(request: str) -> int:
    """The `--tree` process: PATH first on `sys.path`, this tool's folder off it."""
    arguments = json.loads(request)
    here = str(Path(__file__).resolve().parent)
    sys.path[:] = [arguments["tree"]] + [p for p in sys.path if p and Path(p).resolve() != Path(here)]
    return take(arguments["jobs"], arguments["greeks"], Path(arguments["out"]), Path(arguments["tree"]))


# --- comparing two snapshots ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Row:
    status: str  # "identical", "within margin" or "outside margin"
    max_relative: float  # the largest |difference| over `scale`
    scale: float
    reason: str = ""


def margin(dtype: np.dtype) -> float:
    if dtype.kind != "f":
        return 0.0
    return MARGINS.get(np.dtype(dtype), NARROW_MARGIN)


def _scale(key: str, reference: Mapping[str, np.ndarray], array: np.ndarray) -> float:
    """The reference array's largest absolute value; a Greek's trade's value today."""
    greek = _GREEK.match(key)
    if greek:
        values = reference.get(f"{greek['job']}/portfolio/base_npv_per_trade")
        if values is not None and int(greek["trade"]) < np.size(values):
            value = abs(float(np.ravel(values)[int(greek["trade"])]))
            if value > 0.0:
                return value
    finite = array[np.isfinite(array)] if array.dtype.kind == "f" else array
    return float(np.max(np.abs(finite), initial=0.0))


def compare_arrays(reference: Mapping[str, np.ndarray], candidate: Mapping[str, np.ndarray]) -> Dict[str, Row]:
    """A `Row` per key the two have in common (see the module docstring)."""
    rows = {}
    for key in sorted(set(reference) & set(candidate)):
        a, b = np.asarray(reference[key]), np.asarray(candidate[key])
        if a.shape != b.shape or a.dtype != b.dtype:
            rows[key] = Row("outside margin", float("inf"), 0.0, f"{a.dtype}{a.shape} -> {b.dtype}{b.shape}")
            continue
        if np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
            rows[key] = Row("identical", 0.0, _scale(key, reference, a))
            continue
        if a.dtype.kind != "f":
            rows[key] = Row("outside margin", float("inf"), 0.0, "integers differ")
            continue
        if not np.array_equal(np.isfinite(a), np.isfinite(b)) or not np.array_equal(np.isnan(a), np.isnan(b)):
            rows[key] = Row("outside margin", float("inf"), 0.0, "non-finite values differ")
            continue
        finite = np.isfinite(a)
        scale = _scale(key, reference, a)
        difference = float(np.max(np.abs(a[finite].astype(np.float64) - b[finite].astype(np.float64)), initial=0.0))
        relative = difference / scale if scale else difference
        rows[key] = Row("within margin" if relative <= margin(a.dtype) else "outside margin", relative, scale)
    return rows


def _load(path: Path) -> Dict[str, np.ndarray]:
    path = path / "snapshot.npz" if path.is_dir() else path
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def compare(reference_path: Path, candidate_path: Path) -> int:
    reference, candidate = _load(reference_path), _load(candidate_path)
    rows = compare_arrays(reference, candidate)
    for key, row in rows.items():
        detail = f"  ({row.reason})" if row.reason else ""
        print(f"{row.status:<14}  {key}  max rel diff {row.max_relative:.3e}{detail}")
    counts = {status: sum(r.status == status for r in rows.values())
              for status in ("identical", "within margin", "outside margin")}
    print(f"{len(rows)} arrays compared: " + ", ".join(f"{status}: {n}" for status, n in counts.items()))
    worst: Dict[str, float] = {}
    for key, row in rows.items():
        group = key.split("/", 1)[0]
        worst[group] = max(worst.get(group, 0.0), row.max_relative)
    for group, value in worst.items():
        print(f"  {group}: largest relative difference {value:.3e}")
    outside = sorted({key.split("/", 1)[0] for key, row in rows.items() if row.status == "outside margin"})
    if outside:
        print("groups outside the margin: " + ", ".join(outside))
    only_reference, only_candidate = sorted(set(reference) - set(candidate)), sorted(set(candidate) - set(reference))
    for label, keys in (("only in the reference", only_reference), ("only in the candidate", only_candidate)):
        if keys:
            print(f"{label} ({len(keys)}): " + ", ".join(keys))
    if only_reference or only_candidate:
        return 2
    return 1 if outside else 0


# --- the command line ----------------------------------------------------------------------------------

def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["_worker"]:
        return _worker(argv[1])
    parser = argparse.ArgumentParser(prog="python -m benchmarks.snapshot",
                                     description="The golden snapshot (see the module docstring).")
    commands = parser.add_subparsers(dest="command", required=True)
    taking = commands.add_parser("take", help="snapshot the job list")
    taking.add_argument("--greeks", action="store_true", help="include the Greeks (slow, ~10 GB)")
    taking.add_argument("--jobs", default="", help="comma-separated job names (default: the whole list)")
    taking.add_argument("--out", type=Path, help="new or empty directory (default: a fresh one under output/snapshot/)")
    taking.add_argument("--tree", type=Path, help="snapshot another checkout with this job list")
    comparing = commands.add_parser("compare", help="compare two snapshots within the margin")
    comparing.add_argument("reference", type=Path)
    comparing.add_argument("candidate", type=Path)
    listing = commands.add_parser("list", help="print the job list")
    listing.add_argument("--greeks", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "compare":
        return compare(args.reference, args.candidate)
    if args.command == "list":
        for name, job in jobs(args.greeks).items():
            print(f"{name:<12} {'greeks  ' if job.greeks else '        '}{job.description}")
        return 0
    names = [n for n in args.jobs.split(",") if n]
    if args.out is None:
        from demos.benchmark_reporting import default_out
        args.out = default_out("snapshot")
    elif args.out.exists() and any(args.out.iterdir()):
        parser.error("output directory must be empty")
    if args.tree is not None:
        if not args.tree.is_dir():
            parser.error(f"--tree {args.tree} is not a directory")
        return _take_in(args.tree, names, args.greeks, args.out)
    return take(names, args.greeks, args.out, ROOT)


if __name__ == "__main__":
    sys.exit(main())
