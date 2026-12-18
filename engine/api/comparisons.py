"""
The comparison call (decision A-31; docs/reference/http-api.md): one request runs one portfolio
as several variants (an engine, a backend, a precision), each an ordinary run on a host of its
backend, and compares their results against one or more oracles before answering.

    POST /comparisons                  `ComparisonRequestSchema`: checked whole, every run submitted
    GET  /comparisons/{id}[?wait=N]    its runs' statuses, and its document once every run is finished
    POST /comparisons/{id}/cancel      cancel its unfinished runs; it completes with what it has
    POST /comparisons/{id}/retry       submit again the runs that failed, were interrupted or
                                       cancelled, or whose host cannot be reached

**Variants.** Each changes only the request's `engine`, `config.execution.backend` and
`config.precision`; a run of ORE's is on a CPU. `repeats` adds that many more runs of each variant,
so its first run (which compiles) and its warm runs are timed apart.

**Hosts** (`backend_hosts`): `JAX_RISK_BACKENDS`, a JSON object of backend -> the base URL of a host
whose API serves it (`{"gpu": "http://10.0.0.5:8000"}`). A backend it does not name, and `default`,
run on this API's own queue. Each run carries its backend, so a host of another refuses it by name.
Every run is submitted at once; each host's worker runs its queue one job at a time, so runs on one
host never overlap, and runs on different hosts may.

**State.** A comparison's row (`engine.api.job_queue`) holds its request and its runs. Its status
is found when read (`advance`): a remote run that finished is copied into this queue (its result,
artifacts and timing, `JobQueue.import_run`: a cloud host deletes itself), and once every run is
finished the document is built and stored, once. A host that cannot be reached leaves its run
`unreachable` until it answers again, the comparison is cancelled, or the run is retried.

**Oracles.** Any variant, or an earlier run of this queue (`{"name", "run_id"}`); several may be
named. Unnamed, every variant that is the engine at the default precision (float64) is one; with
none the call is refused. ORE is never added. An earlier run is refused by name when its request
differs from this one's in anything but its engine, precision and execution; when it is ORE's and
ORE's inputs for this request fingerprint otherwise (`engine.ore.run.inputs_sha256`: our
translation, the request or ORE's version changed); or when it is the engine's and the engine's
source files, jax or jaxlib differ (`engine.run.EngineIdentity`).

**The document.** Problems first (runs not done, figures outside tolerance, formats emulated), then
the results' own warnings, each once with the variants it applies to; each variant's runs, devices,
formats and timing (queue wait, run time,
compile time, measured by its host's worker); each run against each oracle figure by figure
(`engine.api.compare`), with the P&L attribution test for market risk; and the speedup of each
against each oracle. Nothing is withheld for being inaccurate.
"""
import copy
import json
import os
import statistics
import threading
import time
from typing import Callable, Dict, List, Literal, Mapping, Optional, Sequence, Union
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from engine.api.artifacts import read_array
from engine.api.compare import ARRAYS, Tolerance, attribution, compare, figures
from engine.api.job_queue import DONE, PENDING, RUNNING, TERMINAL, Comparison, JobQueue
from engine.api.requests import PrecisionSchema, RunRequestSchema
from engine.precision import Precision
from engine.run import ENGINES, RunRequest, engine_identity

#: The variable naming each backend's host.
BACKENDS_VARIABLE = "JAX_RISK_BACKENDS"
#: The backends a variant names (`engine.precision.ExecutionPolicy`'s).
BACKENDS = ("default", "cpu", "gpu", "tpu")
#: A run whose host does not answer.
UNREACHABLE = "unreachable"
#: What a run of the request may differ in from an earlier run named as an oracle.
_VARIABLE_FIELDS = ("engine", "idempotency_key", "keep")
_VARIABLE_CONFIG = ("precision", "execution")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VariantSchema(_Strict):
    """One variant: the engine, the backend and the precision of its runs (the request's own
    precision when null)."""
    engine: Literal[ENGINES] = "jax"
    backend: Literal[BACKENDS] = "default"
    precision: Optional[PrecisionSchema] = None


class EarlierRunSchema(_Strict):
    """An earlier run of this queue named as an oracle, under `name`."""
    name: str = Field(min_length=1)
    run_id: str = Field(min_length=1)


class ToleranceSchema(_Strict):
    """`engine.api.compare.Tolerance`."""
    rtol: float = Field(default=Tolerance.rtol, ge=0.0)
    atol: float = Field(default=Tolerance.atol, ge=0.0)
    sampling_sigmas: float = Field(default=Tolerance.sampling_sigmas, gt=0.0)


class ComparisonRequestSchema(_Strict):
    """The comparison call's body (see the module docstring)."""
    request: RunRequestSchema
    variants: Dict[str, VariantSchema] = Field(min_length=1)
    oracles: Optional[List[Union[str, EarlierRunSchema]]] = None
    repeats: int = Field(default=0, ge=0, le=100)
    tolerance: ToleranceSchema = Field(default_factory=ToleranceSchema)
    keep: bool = False


def backend_hosts(environ: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """`JAX_RISK_BACKENDS`: backend -> its host's base URL; empty when unset."""
    text = (os.environ if environ is None else environ).get(BACKENDS_VARIABLE, "").strip()
    if not text:
        return {}
    try:
        hosts = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"{BACKENDS_VARIABLE}: not JSON ({exc})") from None
    if not isinstance(hosts, dict) or any(b not in BACKENDS[1:] for b in hosts) or any(
            not isinstance(u, str) or urlsplit(u).scheme not in ("http", "https") for u in hosts.values()):
        raise ValueError(f"{BACKENDS_VARIABLE}: a JSON object of backend ({', '.join(BACKENDS[1:])}) -> http(s) URL; "
                         f"got {text!r}")
    return {backend: url.rstrip("/") for backend, url in hosts.items()}


# --- the runs of a request ----------------------------------------------------------------------

def variant_body(request: Mapping, variant: VariantSchema, keep: bool) -> dict:
    """The run request of `variant`: `request` (a run request's JSON) with its engine, backend
    and precision, kept as the comparison is."""
    body = copy.deepcopy(dict(request))
    body.pop("idempotency_key", None)
    body.update(engine=variant.engine, keep=keep)
    config = body.setdefault("config", {})
    execution = dict(config.get("execution") or {})
    if variant.precision is not None:
        precision = variant.precision.model_dump(mode="json")
        # One execution policy: a precision's own (its deprecated `execution`), in `config.execution`.
        execution.update(precision.pop("execution", None) or {})
        config["precision"] = precision
    backend = run_backend(variant)
    if backend != "default":
        execution["backend"] = backend
    if execution:
        config["execution"] = execution
    return body


def run_backend(variant: VariantSchema) -> str:
    """The backend a variant runs on: its own, a run of ORE's on a CPU."""
    return "cpu" if variant.engine == "ore" and variant.backend == "default" else variant.backend


def is_reference(request: RunRequest) -> bool:
    """Whether a run is the engine at the default precision (float64): a default oracle."""
    precision = request.config.precision
    return request.engine == "jax" and precision == Precision(execution=precision.execution)


def oracles_of(schema: ComparisonRequestSchema) -> List[Union[str, EarlierRunSchema]]:
    """The comparison's oracles: those it names, else every variant that is the engine at the
    default precision."""
    if schema.oracles is not None:
        return list(schema.oracles)
    request = schema.request.model_dump(mode="json")
    return [name for name, variant in schema.variants.items()
            if is_reference(RunRequestSchema.model_validate(variant_body(request, variant, False)).to_dataclass())]


def _without_variables(body: Mapping) -> dict:
    """A run request's JSON without what a variant may change."""
    body = {k: v for k, v in body.items() if k not in _VARIABLE_FIELDS}
    body["config"] = {k: v for k, v in body.get("config", {}).items() if k not in _VARIABLE_CONFIG}
    return body


# --- hosts --------------------------------------------------------------------------------------

class LocalHost:
    """This API's own queue and worker: `ensure_worker` starts the worker if it is needed."""

    url: Optional[str] = None

    def __init__(self, queue: JobQueue, ensure_worker: Callable[[], None], conflict: Callable[[], Optional[str]]):
        self.queue, self.ensure_worker, self.conflict = queue, ensure_worker, conflict

    def submit(self, body: dict) -> str:
        conflict = self.conflict()
        if conflict is not None:
            raise ValueError(conflict)
        run_id = self.queue.submit(json.dumps(body).encode("utf-8"), keep=body.get("keep", False))
        self.ensure_worker()
        return run_id

    def state(self, run_id: str) -> dict:
        job = self.queue.summary(run_id)
        if job is None:
            return {"status": UNREACHABLE, "error": f"run {run_id} is not in this queue (purged?)"}
        if job.status == PENDING:
            self.ensure_worker()
        return {"status": job.status, "error": job.error}

    def cancel(self, run_id: str) -> None:
        self.queue.cancel(run_id)


class RemoteHost:
    """Another host's API at `url`, over HTTP (`client`: an `httpx.Client`, made if not given)."""

    def __init__(self, url: str, client=None, timeout: float = 30.0):
        import httpx

        self.url = url
        self.client = client or httpx.Client(base_url=url, timeout=timeout, trust_env=False)

    def submit(self, body: dict) -> str:
        import httpx

        try:
            response = self.client.post("/runs", json=body)
        except httpx.TransportError as exc:
            raise ConnectionError(f"the {self.url} host did not answer: {exc!r}") from None
        if response.status_code >= 400:
            raise ValueError(f"the {self.url} host refused the run: {response.status_code} {response.text}")
        return response.json()["run_id"]

    def state(self, run_id: str) -> dict:
        try:
            response = self.client.get(f"/runs/{run_id}")
            response.raise_for_status()
            return response.json()
        except Exception as exc:  # a host gone (a cloud machine deleted) or not answering
            return {"status": UNREACHABLE, "error": f"the {self.url} host did not answer: {exc!r}"}

    def cancel(self, run_id: str) -> None:
        try:
            self.client.post(f"/runs/{run_id}/cancel")
        except Exception:
            pass  # unreachable: nothing to cancel there that this queue could stop

    def artifact(self, url: str) -> bytes:
        response = self.client.get(url)
        response.raise_for_status()
        return response.content


# --- the comparison -----------------------------------------------------------------------------

class Comparisons:
    """The comparisons of this API's queue, their runs on `local` or on the hosts of `hosts`
    (backend -> URL; `remote(url)` a client of one)."""

    def __init__(self, local: LocalHost, hosts: Optional[Mapping[str, str]] = None,
                 remote: Callable[[str], RemoteHost] = RemoteHost):
        self.local, self.hosts, self.remote = local, dict(hosts or {}), remote
        self._remotes: Dict[str, RemoteHost] = {}
        self._lock = threading.Lock()  # one advance of a comparison at a time in this process

    @property
    def queue(self) -> JobQueue:
        return self.local.queue

    def _host(self, url: Optional[str]):
        if url is None:
            return self.local
        if url not in self._remotes:
            self._remotes[url] = self.remote(url)
        return self._remotes[url]

    def _host_of(self, variant: VariantSchema) -> Optional[str]:
        return self.hosts.get(run_backend(variant))

    # submission ---------------------------------------------------------------------------------

    def check(self, schema: ComparisonRequestSchema) -> Dict[str, dict]:
        """Refuse what the comparison cannot run, naming it, before any run is submitted: a variant
        whose run its engine would refuse, an oracle that is no variant, an earlier run that is not
        this request's or is stale (see the module docstring). Each variant's run request."""
        request_json = schema.request.model_dump(mode="json")
        bodies = {}
        for name, variant in schema.variants.items():
            body = variant_body(request_json, variant, schema.keep)
            try:
                RunRequestSchema.model_validate(body).check()
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"variants.{name}: {exc.args[0] if isinstance(exc, KeyError) else exc}") from None
            bodies[name] = body
        oracles = oracles_of(schema)
        if not oracles:
            raise ValueError("oracles: none named, and no variant is the engine at the default precision (float64), "
                             "the default oracle; name a variant or an earlier run")
        for oracle in oracles:
            if isinstance(oracle, str):
                if oracle not in schema.variants:
                    raise ValueError(f"oracles: {oracle!r} is not a variant; variants are {list(schema.variants)}")
            elif oracle.name in schema.variants:
                raise ValueError(f"oracles: the earlier run's name {oracle.name!r} is a variant's")
            else:
                self._check_earlier(oracle, schema, request_json)
        return bodies

    def _check_earlier(self, oracle: EarlierRunSchema, schema: ComparisonRequestSchema, request_json: dict) -> None:
        where = f"oracles: the earlier run {oracle.run_id} ({oracle.name!r})"
        job = self.queue.get(oracle.run_id)
        if job is None or job.status != DONE:
            raise ValueError(f"{where} is {'not in this queue' if job is None else job.status}, not done")
        earlier = json.loads(job.request)
        mine = RunRequestSchema.model_validate(request_json).model_dump(mode="json")
        theirs = RunRequestSchema.model_validate(earlier).model_dump(mode="json")
        if _without_variables(mine) != _without_variables(theirs):
            raise ValueError(f"{where} is of another request: it differs from this one beyond engine, precision and "
                             f"execution")
        result = json.loads(job.result)
        identity = result["engine"]
        if identity.get("name") == "ore":
            from engine.ore.run import inputs_sha256

            ore = variant_body(request_json, VariantSchema(engine="ore"), False)
            if inputs_sha256(RunRequestSchema.model_validate(ore).to_dataclass()) != result.get("ore_inputs_sha256"):
                raise ValueError(f"{where} is stale: ORE would be given other inputs for this request now (our "
                                 f"translation, or ORE's version, changed); run ORE again")
            return
        now = engine_identity()
        for field in ("source_sha256", "jax", "jaxlib"):
            if identity.get(field) != getattr(now, field):
                raise ValueError(f"{where} is stale: computed by another engine ({field} differs); run it again")

    def submit(self, schema: ComparisonRequestSchema, body: bytes) -> str:
        """Check `schema` (`check`), submit every run, record the comparison; its id."""
        bodies = self.check(schema)
        runs = []
        try:
            for name, variant in schema.variants.items():
                host = self._host_of(variant)
                for repeat in range(schema.repeats + 1):
                    run_id = self._host(host).submit(bodies[name])
                    runs.append({"variant": name, "repeat": repeat, "host": host, "run_id": run_id,
                                 "local_id": run_id if host is None else None, "status": PENDING, "error": None})
        except BaseException:
            for run in runs:  # a host refused or did not answer: no run of a comparison never made
                self._host(run["host"]).cancel(run["run_id"])
            raise
        return self.queue.submit_comparison(body, json.dumps(runs), keep=schema.keep)

    # reading ------------------------------------------------------------------------------------

    def advance(self, comparison_id: str) -> Optional[Comparison]:
        """The comparison with its runs' statuses brought up to date: a remote run that finished
        imported, the document built once every run is finished (see the module docstring); None
        for an unknown id."""
        with self._lock:
            row = self.queue.comparison(comparison_id)
            if row is None or row.result is not None:
                return row
            runs = json.loads(row.runs)
            for run in runs:
                if run["status"] in TERMINAL:
                    continue
                state = self._host(run["host"]).state(run["run_id"])
                run["status"], run["error"] = state["status"], state.get("error")
                if run["status"] == DONE and run["local_id"] is None:
                    run["local_id"] = self._import(run, state, row)
                if row.cancel_requested and run["status"] == UNREACHABLE:
                    run["status"] = "cancelled"
            if all(run["status"] in TERMINAL for run in runs):
                schema = ComparisonRequestSchema.model_validate_json(row.request)
                document = comparison_document(comparison_id, schema, runs, self.queue)
                self.queue.finish_comparison(comparison_id, json.dumps(runs), json.dumps(document, allow_nan=False))
            else:
                self.queue.update_comparison_runs(comparison_id, json.dumps(runs))
            return self.queue.comparison(comparison_id)

    def _import(self, run: dict, state: dict, row: Comparison) -> str:
        """A remote run that finished, copied into this queue with its artifacts; its id here."""
        host = self._host(run["host"])
        document = state["result"]
        artifacts = {}
        for name, (section, key) in ARRAYS.items():
            output = (document.get(section) or {}).get(key)
            if output is not None and output["form"] == "artifact":
                artifacts[key] = [host.artifact(chunk["url"]) for chunk in output["chunks"]]
        schema = ComparisonRequestSchema.model_validate_json(row.request)
        body = variant_body(schema.request.model_dump(mode="json"), schema.variants[run["variant"]], schema.keep)

        def under(job_id: str) -> str:
            moved = copy.deepcopy(document)
            moved["run_id"] = job_id
            for section, key in ARRAYS.values():
                output = (moved.get(section) or {}).get(key)
                for chunk in (output or {}).get("chunks", []):
                    chunk["url"] = chunk["url"].replace(f"/runs/{run['run_id']}/", f"/runs/{job_id}/")
            return json.dumps(moved, allow_nan=False)

        return self.queue.import_run(
            json.dumps(body).encode("utf-8"), under, origin=f"{run['host']}/runs/{run['run_id']}",
            worker=state.get("worker"), submitted=state["submitted_at"], started=state.get("started_at"),
            finished=state["finished_at"], compiles=state.get("compiles"), compile_seconds=state.get("compile_seconds"),
            keep=schema.keep, artifacts=artifacts)

    def cancel(self, comparison_id: str) -> Optional[Comparison]:
        """Cancel every unfinished run; the comparison then completes with what it has."""
        row = self.queue.comparison(comparison_id)
        if row is None:
            return None
        self.queue.cancel_comparison(comparison_id)
        for run in json.loads(row.runs):
            if run["status"] not in TERMINAL:
                self._host(run["host"]).cancel(run["run_id"])
        return self.advance(comparison_id)

    def retry(self, comparison_id: str) -> Optional[Comparison]:
        """Submit again each run that failed, was interrupted or cancelled, or whose host cannot be
        reached; a finished comparison runs again, its document rebuilt when they finish."""
        with self._lock:
            row = self.queue.comparison(comparison_id)
            if row is None:
                return None
            schema = ComparisonRequestSchema.model_validate_json(row.request)
            bodies = self.check(schema)
            runs = json.loads(row.runs)
            for run in runs:
                if run["status"] in (DONE, PENDING, RUNNING):
                    continue
                run_id = self._host(run["host"]).submit(bodies[run["variant"]])
                run.update(run_id=run_id, local_id=run_id if run["host"] is None else None, status=PENDING, error=None)
            self.queue.reopen_comparison(comparison_id, json.dumps(runs))
        return self.advance(comparison_id)


# --- the document -------------------------------------------------------------------------------

def comparison_document(comparison_id: str, schema: ComparisonRequestSchema, runs: Sequence[dict],
                        queue: JobQueue) -> dict:
    """The comparison of every finished run (see the module docstring)."""
    tolerance = Tolerance(**schema.tolerance.model_dump())
    results, problems, variants, warnings = {}, [], {}, {}
    for name, variant in schema.variants.items():
        mine = [run for run in runs if run["variant"] == name]
        rows = []
        for run in mine:
            job = queue.get(run["local_id"]) if run["local_id"] else None
            rows.append(_run_row(run, job))
            if run["status"] != DONE:
                problems.append(f"{name} run {run['repeat']}: {run['status']}: {_first_line(run['error'])}")
        first = next((run for run in mine if run["repeat"] == 0 and run["status"] == DONE), None)
        if first is not None:
            job = queue.get(first["local_id"])
            document = json.loads(job.result)
            results[name] = (document, figures(document, _arrays(document, job.id, queue)))
            for warning in document.get("warnings", []):
                warnings.setdefault(warning, []).append(name)
            problems += _emulated(name, document)
        variants[name] = {"engine": variant.engine, "backend": run_backend(variant), "runs": rows,
                          "timing": _timing(rows), **(_execution(results[name][0]) if name in results else {})}
    oracles = []
    for oracle in oracles_of(schema):
        if isinstance(oracle, str):
            oracles.append(oracle)
            continue
        job = queue.get(oracle.run_id)
        document = json.loads(job.result)
        results[oracle.name] = (document, figures(document, _arrays(document, job.id, queue)))
        row = _run_row({"variant": oracle.name, "repeat": 0, "host": job.origin, "run_id": job.id,
                        "local_id": job.id, "status": job.status, "error": job.error}, job)
        variants[oracle.name] = {"engine": document["engine"].get("name"), "earlier_run": oracle.run_id, "runs": [row],
                                 "timing": _timing([row]), **_execution(document)}
        oracles.append(oracle.name)
    accuracy, speedups = [], []
    for oracle in oracles:
        for name in schema.variants:
            if name == oracle or name not in results or oracle not in results:
                continue
            (document, mine), (theirs_document, theirs) = results[name], results[oracle]
            same_paths = document["engine"].get("name") == theirs_document["engine"].get("name")
            compared = compare(mine, theirs, same_paths=same_paths, tolerance=tolerance)
            judged = [c for c in compared.values() if c.passes is not None]
            failing = sorted((n for n, c in compared.items() if c.passes is False),
                             key=lambda n: -(compared[n].sigmas or compared[n].relative_error or 0.0))
            accuracy.append({
                "candidate": name, "oracle": oracle, "same_paths": same_paths,
                "passes": all(c.passes for c in judged) if judged else None,
                "judged": len(judged), "unjudged": len(compared) - len(judged), "failing": failing,
                "worst_relative_error": _largest(c.relative_error for c in compared.values() if c.reading == "exact"),
                "worst_sigmas": _largest(c.sigmas for c in compared.values() if c.sigmas is not None),
                "attribution": attribution(mine, theirs),
                "figures": {n: c.to_json() for n, c in compared.items()}})
            if failing:
                worst = compared[failing[0]]
                measure = (f"{worst.sigmas:.3g} standard errors" if worst.sigmas is not None else
                           f"relative error {worst.relative_error:.3g}")
                problems.append(f"{name} against {oracle}: {len(failing)} of {len(judged)} judged figures outside "
                                f"tolerance, the worst {failing[0]} ({measure})")
            mine_seconds, their_seconds = variants[name]["timing"]["seconds"], variants[oracle]["timing"]["seconds"]
            if mine_seconds and their_seconds:
                speedups.append({"candidate": name, "oracle": oracle, "speedup": their_seconds / mine_seconds,
                                 "candidate_hardware": variants[name].get("devices"),
                                 "oracle_hardware": variants[oracle].get("devices")})
    return {"comparison_id": comparison_id, "problems": list(dict.fromkeys(problems)),
            "warnings": [{"text": text, "variants": names} for text, names in warnings.items()], "oracles": oracles,
            "tolerance": schema.tolerance.model_dump(), "variants": variants, "accuracy": accuracy,
            "speedups": speedups}


def _run_row(run: Mapping, job) -> dict:
    """One run: where it ran, its status, and its timing as its host's worker measured it."""
    row = {"repeat": run["repeat"], "host": run["host"] or "local", "run_id": run["run_id"],
           "local_id": run["local_id"], "status": run["status"], "error": run["error"]}
    if job is not None and job.started is not None and job.finished is not None:
        row.update(queue_seconds=job.started - job.submitted, run_seconds=job.finished - job.started,
                   compiles=job.compiles, compile_seconds=job.compile_seconds, worker=job.worker)
    return row


def _timing(rows: Sequence[dict]) -> dict:
    """A variant's first run time, its warm runs' median, and the time its speedups read: the warm
    median when there are warm runs, else the first run's."""
    done = [r for r in rows if r["status"] == DONE and "run_seconds" in r]
    first = next((r["run_seconds"] for r in done if r["repeat"] == 0), None)
    warm = [r["run_seconds"] for r in done if r["repeat"] > 0]
    median = statistics.median(warm) if warm else None
    return {"first_seconds": first, "warm_median_seconds": median, "warm_runs": len(warm),
            "first_compile_seconds": next((r.get("compile_seconds") for r in done if r["repeat"] == 0), None),
            "seconds": median if median is not None else first}


def _execution(document: Mapping) -> dict:
    """Where and how a run computed: its engine's name, devices and backend, each format's
    product (native or emulated)."""
    report = next((document[s]["precision"] for s in ("market_risk", "exposure")
                   if document.get(s) and document[s].get("precision")), None)
    out = {"engine_identity": document["engine"]}
    if report is not None:
        out.update(devices=report["devices"], device_backend=report["backend"], products=report.get("products", {}))
    else:
        out.update(devices=["cpu"] if document["engine"].get("name") == "ore" else None,
                   ore_threads=document.get("numerics", {}).get("ore_threads"))
    return out


def _emulated(name: str, document: Mapping) -> List[str]:
    report = next((document[s]["precision"] for s in ("market_risk", "exposure")
                   if document.get(s) and document[s].get("precision")), None)
    return [f"{name}: the {fmt} products were {how}, not native: accuracy evidence, not speed evidence"
            for fmt, how in ((report or {}).get("products") or {}).items() if how != "native"]


def _arrays(document: Mapping, job_id: str, queue: JobQueue) -> dict:
    """The large arrays `document` carries by reference, read from this queue."""
    def fetch(url: str) -> bytes:
        *_, run_id, _, name, chunk = url.split("/")
        data = queue.artifact(run_id, name, int(chunk))
        if data is None:
            raise ValueError(f"run {job_id} has no chunk {url}")
        return data

    out = {}
    for name, (section, key) in ARRAYS.items():
        output = (document.get(section) or {}).get(key)
        if output is not None and output["form"] == "artifact":
            out[name] = read_array(output, fetch)
    return out


def _largest(values) -> Optional[float]:
    values = [v for v in values if v is not None]
    return max(values) if values else None


def _first_line(text: Optional[str]) -> str:
    lines = [line for line in (text or "").strip().splitlines() if line.strip()]
    return lines[-1] if lines else "(no reason given)"


def status_document(row: Comparison) -> dict:
    """A comparison as `GET /comparisons/{id}` answers it."""
    runs = json.loads(row.runs)
    finished = row.finished
    return {"comparison_id": row.id, "status": row.status, "cancel_requested": row.cancel_requested,
            "keep": row.keep, "submitted_at": row.submitted, "finished_at": finished,
            "runs": [{k: run[k] for k in ("variant", "repeat", "host", "run_id", "local_id", "status", "error")}
                     for run in runs],
            "result": json.loads(row.result) if row.result is not None else None}


def wait(advance: Callable[[], Optional[Comparison]], seconds: float, poll: float = 0.5) -> Optional[Comparison]:
    """`advance()` until the comparison is done or `seconds` have passed."""
    deadline = time.monotonic() + seconds
    row = advance()
    while row is not None and row.result is None and time.monotonic() < deadline:
        time.sleep(min(poll, max(0.0, deadline - time.monotonic())))
        row = advance()
    return row
