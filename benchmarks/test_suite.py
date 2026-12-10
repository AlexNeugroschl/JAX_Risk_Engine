"""Run every collected test in bounded fresh processes, with retained JUnit evidence (I-27).

This is the full suite, partitioned by collected node IDs; no tests are silently dropped.
Each batch's row in `suite.json` records its wall time and the peak memory of its processes
(`demos.benchmark_reporting.launch_worker`).

`--isolate PATTERN` (repeatable) runs every test function whose node IDs match in a batch of its
own, all of its parametrized cases in one process, whatever `--batch-size`: a file whose
functions each need a process to themselves (I-27). A pattern is a glob over node IDs
(`*::test_sweep*`), or a test file's path (`tests/test_x.py`), which matches every node in it.
Those batches run after the others, in collection order.

`--jobs N` runs N batches at once (default one, in order), each still a fresh process; on Windows
no more than the free commit charge holds at 4 GiB a process (`tests.support.process_memory`,
the cap `pytest -n auto` has there). Rows are written in batch order whatever order the batches
finish in; the workers' output goes to their logs only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fnmatch
import hashlib
import math
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET

from demos.benchmark_reporting import atomic_json, default_out, launch_worker
from tests.support.process_memory import processes_the_commit_charge_holds


def junit_counts(path):
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    if not suites:
        raise ValueError("JUnit report contains no test suites")
    return {key: sum(int(s.get(key, "0")) for s in suites)
            for key in ("tests", "failures", "errors", "skipped")}


def isolated(node, patterns):
    return any(fnmatch.fnmatchcase(node, p) or node.startswith(p + "::") for p in patterns)


def batches_of(nodes, size, isolate=()):
    """`nodes` in batches of `size`, in order, except those matching `isolate`: one batch per
    test function (its node ID without the parametrization), after the others."""
    regular = [n for n in nodes if not isolated(n, isolate)]
    functions = {}
    for node in nodes:
        if isolated(node, isolate):
            functions.setdefault(node.split("[", 1)[0], []).append(node)
    return [regular[i:i + size] for i in range(0, len(regular), size)] + list(functions.values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new or empty directory (default: a fresh one under output/test_suite/)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=1200.)
    parser.add_argument("--markers", help="optional pytest marker expression; omit for the full suite")
    parser.add_argument("--isolate", action="append", default=[], metavar="PATTERN",
                        help="run each test function matching PATTERN (a node-ID glob or a test file) in a batch "
                             "of its own; repeatable")
    parser.add_argument("--jobs", type=int, metavar="N",
                        help="run N batches at once (default one); on Windows at most as many as the free commit "
                             "charge holds at 4 GiB each, as `pytest -n auto` here")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("batch size and finite timeout must be positive")
    if not all(args.isolate):
        parser.error("--isolate needs a non-empty pattern")
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be positive")
    args.out = args.out or default_out("test_suite")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("output directory must be empty")
    select = ["-m", args.markers] if args.markers else []
    collection = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "tests/", *select],
                                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    (args.out / "collection.log").write_text(collection.stdout + collection.stderr, encoding="utf-8")
    nodes = [line.strip() for line in collection.stdout.splitlines() if re.match(r"^tests[/\\].+::", line)]
    if collection.returncode or not nodes or len(nodes) != len(set(nodes)):
        raise ValueError("test collection failed, was empty or contained duplicate node IDs; see collection.log")
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    for folder in ("engine", "tests", "benchmarks", "demos"):
        for path in sorted((root / folder).rglob("*.py")):
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    batches = batches_of(nodes, args.batch_size, args.isolate)
    data = {"schema_version": 1, "source_digest": digest.hexdigest(), "collected": len(nodes),
            "markers": args.markers, "batch_size": args.batch_size, "batches": [], "complete": False}
    if args.isolate:
        data["isolate"] = args.isolate
    jobs = 1
    if args.jobs is not None:
        jobs = processes_the_commit_charge_holds(args.jobs)
        data.update(jobs=args.jobs, jobs_started=jobs)
        if jobs < args.jobs:
            print(f"--jobs {args.jobs}: {jobs} at once, as many as the free commit charge holds", flush=True)
    atomic_json(args.out / "manifest.json", {**data, "nodes": nodes})
    lock = threading.Lock()

    def record(row):
        with lock:
            data["batches"] = sorted(data["batches"] + [row], key=lambda r: r["batch"])
            data["complete"] = len(data["batches"]) == len(batches) and all(r["passes"] for r in data["batches"])
            atomic_json(args.out / "suite.json", data)

    def run(i, batch):
        destination = args.out / f"batch-{i:04d}"
        destination.mkdir()
        junit = destination.resolve() / "junit.xml"
        command = [sys.executable, "-m", "pytest", "-q", *batch, f"--junitxml={junit}"]
        print(f"Batch {i + 1}/{len(batches)}: {len(batch)} tests", flush=True)
        usage, began = {}, time.monotonic()
        code = launch_worker(command, destination, args.timeout, usage=usage, echo=jobs == 1)
        row = {"batch": i, "nodes": batch, "exit_code": code, "passes": False,
               "wall_seconds": round(time.monotonic() - began, 3), **usage}
        try:
            counts = junit_counts(junit)
            row["counts"] = counts
            log = (destination / "worker.log").read_text(encoding="utf-8")
            summary = bool(re.search(r"\b\d+ (?:passed|skipped|xfailed)\b.*in [\d.]+s", log))
            row["passes"] = (code == 0 and counts["tests"] == len(batch)
                             and not counts["errors"] and not counts["failures"] and summary)
        except (OSError, ValueError, ET.ParseError) as exc:
            row["reason"] = str(exc)
        if jobs > 1:
            print(f"Batch {i + 1}/{len(batches)} done: {'passed' if row['passes'] else 'FAILED'} "
                  f"in {row['wall_seconds']:.0f} s", flush=True)
        record(row)

    if jobs == 1:
        for i, batch in enumerate(batches):
            run(i, batch)
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for future in [pool.submit(run, i, batch) for i, batch in enumerate(batches)]:
                future.result()
    print(f"Collected {len(nodes)}; complete={data['complete']}; "
          f"failed batches={sum(not r['passes'] for r in data['batches'])}", flush=True)
    return 0 if data["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
