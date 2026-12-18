# Benchmarks and precision comparisons

## The benchmark: through the API, against ORE

The benchmark measures the system as it is meant to run: through the API, each figure read
against ORE and against the engine's own float64 by the API itself. Each workload, count and seed
is one comparison call (`POST /comparisons`, decision A-31): the workload's run request once,
a variant per backend and format, and ORE, each an ordinary run on a host of its backend.

```powershell
.venv/Scripts/python.exe -m benchmarks.comparison --out output/comparison/smoke `
  --workloads comparison_single comparison_portfolio --paths 128 `
  --variants cpu:float64 cpu:float32 --ore
```

Without `--api URL` the command starts an API on this machine (its job queue `--queue`, by default
in `--out`; its worker's CPU split into `--cpu-devices` devices, 8 by default). Runs for a GPU or
TPU go to the host the API's `JAX_RISK_BACKENDS` names for that backend (`{"gpu":
"http://<h100>:8000"}`); the rest run on the API's own queue.

### What is compared

**Variants** (`--variants backend:format ...`): the engine on `cpu`, `gpu` or `tpu`, each in a
format. `float64` is the engine's reference; every other format is float32 throughout, with the
matrix products of pricing in the named format: `float32`, `bfloat16_3x` (three passes),
`bfloat16`, `float16`, `float8_e4m3fn`, `float8_e5m2`, each one pass per product, FP16 and FP8
operands scaled into range by powers of two (`ProductOptions.single`). Nothing in these names
float64, so every device is asked the same arithmetic and such a run turns JAX's 64-bit mode off
(I-130). `tpu:float64` is reported unsupported (a TPU has no float64 units). The document says
whether a device ran a format natively or emulated it; an emulated row is accuracy evidence,
never speed evidence. **ORE** (`--ore`): ORE as an engine (decision A-30) on a CPU, its trades split
over every logical CPU of its host.

**Oracles**: ORE (a variant, or an earlier run, `--ore-from`) and the engine's float64 on a CPU
(`cpu:float64`, when it is a variant). Each variant is read against each.

**Workloads** (`--workloads`):

| Name | Trades | Options |
|---|---|---|
| `comparison_single` | One payer swap | — |
| `comparison_portfolio` | Two swaps, a European, a Bermudan and a bond | Fixed LGM, coarse grid |
| `american_swaptions` | 100 American swaptions in USD, 1 month to 20 years to the first exercise, on swaps of 2 to 30 years | Recalibrated in every scenario, ORE's default grid |
| `american_exposure` | The same 100 Americans: their exposure, one calibrated LGM simulated to the book's last maturity (`--paths` is the paths) | Calibrated once, as ORE's exposure simulation keeps them; ORE's default grid |

The first two are the default, a smoke test. The other two are the workloads to time, and measure
different things. In `american_swaptions` every scenario recalibrates every option, so each has a
model of its own and nothing shares its rollback: the engine interpolates it as ORE does (decision
A-29), no matrix product, so the low formats change little but the cashflows' products. It measures
FP32 speed and ORE parity. In `american_exposure` every path of a date shares one model per option,
so the rollback is one matrix product per step: it measures what BF16 and FP8 buy. Its book is
kept in [data/american_swaptions.json.gz](data/american_swaptions.json.gz), so that every machine and
every later version prices the same trades. The [dataset generator](../dataset/README.md) wrote it:

```bash
python -m dataset build --mix american=100 --currencies USD --analytics market_risk
```

Market risk's scenarios are 10-day Monte Carlo moves with the covariance of the book's own 500-day
history, sent as a synthetic history whose overlapping moves are them, so the engine and ORE revalue
the same scenarios (research inputs, not observed history). The exposure workload's model is the
dataset generator's for an exposure run (`dataset.request`: reversion 0.03, a coterminal basket to
ten years, the options' swap index) on the generator's dates to the book's last maturity, 13 dates to
50 years, its calibration tolerance 1e-3 for ORE and the engine alike (the engine fits every basket
to rounding, but ORE's optimizer stops up to a few 1e-4 short on a nearly worthless swaption, and at
1e-4 ORE then refuses the whole run). No cube is returned: the profiles are compared.

**Batch size** (`--batch-size`, 4,096 by default, a run's own default being 256): the scenarios
revalued in one call. Each call has a fixed launch cost on an accelerator. An option takes fewer
where its memory budget, an eighth of the device's memory, holds fewer.

**Repeats** (`--repeats`, 1 by default): warm runs of each variant after its first, which compiles.
The first run and the warm runs' median are both reported, as each host's worker measured them
(queue wait, run time, compile time and count).

### The ORE baseline, run once

On `american_swaptions` ORE takes 0.1 to 0.45 s a trade and scenario on one thread: 128 scenarios
took 527 s on 24 threads (2026-12-17, other work running), so about 2.5 hours for 2,048. On
`american_exposure` it took 0.46 s a trade and path over the 13 dates: an estimated 1 to 2 hours for
the book at 2,048 paths on 24 threads. Its result depends on the request, our translation of it and
ORE, not on the engine, so it is run once, kept, and named as the oracle of later collections on the
same API:

```bash
python -m benchmarks.comparison --api http://127.0.0.1:8000 --out output/comparison/ore-american \
  --workloads american_swaptions american_exposure --paths 2048 --seeds 1 2 3 --variants cpu:float64 --ore
python -m benchmarks.comparison --api http://127.0.0.1:8000 --out output/comparison/h100-american \
  --workloads american_swaptions american_exposure --paths 2048 --seeds 1 2 3 \
  --variants gpu:float64 gpu:float32 gpu:bfloat16 gpu:float8_e4m3fn --ore-from output/comparison/ore-american \
  --expected-gpu H100
```

The API refuses an earlier ORE run that is stale (ORE would be given other inputs for the request
now: our translation, the request or ORE's version changed), and the benchmark then fails by name;
run ORE again. Three seeds are needed for decision A-11's Basel reading; one is enough to match ORE.

### Reading the report

`report.md` lists problems first (runs that did not finish, figures outside tolerance, formats
emulated, the results' warnings), then per workload, count and variant across the seeds: the
devices and products, the first and warm times, and against ORE and against the engine's float64
on a CPU the verdict, the worst error and the speedup. **Nothing is withheld for being inaccurate.**

- **Exact readings** (two runs on the same scenarios or paths: the engine against itself, and market
  risk and today's values against ORE): PASS within `--atol + --rtol * max |oracle|` (1e-8 and 1e-4),
  the worst relative error shown. A float64 run must pass against ORE; the command exits 1 when one
  does not.
- **Sampling readings** (exposure against ORE: each engine draws its own paths, X-1): the worst
  difference in Monte Carlo standard errors, PASS within 4.
- **Basel** (decision A-11, market risk, three seeds or more): the P&L attribution test green against
  ORE at every seed, and the VaR and ES errors' root mean square at most 1% of the figures' spread over
  ORE's seeds.

Speedup is the oracle's seconds over the variant's (warm medians where there are warm runs), on the
hardware each ran on, shown whatever the accuracy beside it. `comparison.json` keeps every
comparison's document: each run's host, ids and timing, each figure's reading, the problems.

The command exits 1 when a comparison did not finish, a run did not run, a float64 run missed ORE,
or (with `--expected-gpu`) a GPU variant ran on another GPU.

## The precision study per device

The direct study, without the API: each case of a comparison workload timed in a fresh process per
device, format and count, its errors against the engine's float64 on the same paths and against
independent float64 reference seeds, with equal-accuracy interpolation
(`tests.support.device_timing`, beside the precision harness's `tests.support.precision_timing`):

```bash
python -m tests.support.device_timing --out output/device-timing/h100 --backends cpu gpu \
  --expected-gpu H100 --formats float64 float32 float16 float8_e4m3fn float8_e5m2 \
  --paths 16384 65536 262144 \
  --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 \
  --reference-seeds 1001 1002 1003 1004 1005 1006 1007 1008 \
  --reference-paths 262144 1048576
```

Reference means, empirical SEs and count-to-count changes are retained. Where an independent
reference's empirical SE is more than 10% of the target error, the speedup is shown and marked as
not resolved by the reference. Supported GPU formats request native arithmetic by default.
`--gemm auto` preserves the inherited emitter for every format; `--gemm default` and
`--gemm cublas` select one explicitly, and process flags remain in the evidence.

## H100 native qualification

On the target Linux host, in the pinned GPU environment:

The worker requests native arithmetic on capable GPUs without an emitter override.
`jax-risk-worker --gpu-gemm cublas` explicitly selects cuBLAS before backend initialization
when qualification calls for it. It cannot switch a running worker per job.

```bash
python -m tests.support.precision_devices --platform gpu --expected-device H100 \
  --formats float16 float16_1x float8_e4m3fn float8_e4m3fn_1x \
  float8_e5m2 float8_e5m2_1x --require-native-fp8 \
  --out output/precision_devices/h100-native --engine-workloads comparison_single comparison_portfolio
```

This retains numerical comparisons with CPU emulation, per-operation optimized HLO,
actual workload HLO and a device trace. FP8 cuBLAS calls and Triton FP8/FP32 dot fusions
are recognized separately; actual instruction use still requires trace inspection.
The matrix includes batched, odd-sized and
matrix-vector products, zeros, cancellation and stochastic rounding. An FP8 custom call
is recorded independently of the dispatch label. Inspect the actual workload trace for
hardware use; these synthetic checks do not certify financial accuracy. Incomplete runs
remain marked incomplete. Repeat after JAX, driver or accelerator-library changes.

## Broader accuracy campaigns

```bash
python -m benchmarks.qualification --out output/qualification/large --tier large \
  --campaigns compute compute_market_risk --cases float32 float16 float8
python -m benchmarks.qualification --out output/qualification/holdout --paths 1024 16384 \
  --campaigns compute --fixture-seeds 40 41 --models LGM HullWhite --grids recorded default \
  --seed-ids 1001 1002 1003 1004 --cases pricing:compute:float16 --multi-currency
```

The tiers are `reproduce` (1K/4K/16K, 16 seeds), `large` (16K/64K/256K, 16 seeds), and
`extended` (256K/1M/4M, 32 seeds). Explicit counts/seeds override a tier. Each point runs
in a fresh process; the harness retains one seed's complete reference and candidate at a
time. Fixture seeds reuse independently priced ORE sweep markets/trades and are separate
from Sobol seed identities. Holdout fixtures and seeds must be disjoint from policy tuning.
The multicurrency option adds correlated USD/EUR rates and simulated FX for exposures.
`--grids default refined` permits FP64 discretization checks separately from precision.

The output retains full measurements, exact workloads/environments, failures and
experimental A-11 evidence. Missing/failed counts cannot establish a passing ceiling.
Results never replace the shipped acceptance records automatically. `--resume` requires
the identical source digest and manifest. No-speedup, failed accuracy and OOM/timeout
results remain results; precision warnings never refuse research runs (D-9).

For recording more independent seeds in an existing campaign, `--seeds 64` now creates
all 64 identities; `--seed-ids 101 203 409` selects explicit identities. Previously the
requested count was silently truncated to the campaign's existing seed list.

## Complete suite evidence

```bash
python -m benchmarks.test_suite --out output/test_suite/full --batch-size 8
```

This collects every node under `tests/` once, runs bounded batches in fresh processes,
and requires successful exits, complete JUnit counts and printed summaries. Manifests,
per-batch logs/JUnit and `suite.json` survive a failed or interrupted run. Only
`complete=true` establishes a complete passing partitioned run. This avoids accumulating
the whole suite's compiled state in long-lived workers (I-27). CI's full job uses it
weekly and on manual dispatch, retaining the artifacts.

Each batch's row in `suite.json` also records `wall_seconds` and the peak memory of its
processes, `peak_memory_bytes`: on Linux and macOS the batch process's maximum resident set
(`peak_memory_measure: "max_rss"`, from `wait4`, covering the descendants it waited for), on
Windows the largest peak working set among the processes of the batch's job object
(`"peak_working_set"`). On Linux a process never returns memory glibc has freed to it without
`malloc_trim`, so its maximum resident set is its high-water mark, not what it held at the end.

Options, all off by default; without them the runner batches and writes as before:

- `--isolate PATTERN` (repeatable) runs every test function matching PATTERN in a batch of its
  own: all of its parametrized cases in one fresh process, whatever `--batch-size`, after the
  other batches. A pattern is a glob over node IDs (`'*::test_the_greeks_are_ores*'`) or a test
  file (`tests/test_ore_parity_sweep.py`, every function in it). The manifest records the patterns.
- `--jobs N` runs N batches at once, each still its own fresh process; on Windows no more than
  the free commit charge holds at 4 GiB a process, as `pytest -n auto` there. Rows are written in
  batch order; each worker's output goes to its `worker.log` only. Measured on 2026-12-09
  (Windows, 24 cores, warm cache, the fast tier's 3,324 tests in batches of eight, interleaved):
  `--jobs 24`, capped to 9 by the commit charge, 410 and 403 s; `pytest -n auto` 268 and 256 s,
  1.55 times faster; one batch at a time, the batches' own times add up to about 3,050 s.

The environment reaches every batch unchanged: `JAX_NUMPY_DTYPE_PROMOTION=strict` (CI's
`slow-strict-dtypes` job) or `JAX_COMPILATION_CACHE_DIR` apply in each batch process.

**The ORE parity sweep's memory.** `tests/test_ore_parity_sweep.py` drops each case's compiled
programs after the case (I-27). Before that, one test function's 34 slow seeds grew in one
process, seed after seed, to 20.6 GB (the Greeks) and 20.0 GB (market risk) on Linux; with it the
Greeks' process peaks at 3.2 GB, at its largest seed, in the same wall time (2026-12-09). The
sweep needs no `--isolate`: batches of eight, or the whole file in one process, fit a 16 GB runner.

### On Linux, from a Windows checkout

CI and the cloud targets are Linux, and memory behaves differently there: check a change to
processes, memory or paths on Linux too. Under WSL2, keep the tree and the virtual environment on
the Linux file system (the home directory), not under `/mnt/c`, and build the environment from
`requirements.txt` with Python 3.11, as CI does.

```bash
# In Git Bash, at the checkout: the tree as it stands, tracked and untracked files, not ignored ones.
git ls-files -co --exclude-standard | grep -v '^reference/' \
  | while read f; do [ -f "$f" ] && echo "$f"; done > tree-files.txt
tar --force-local -cf tree.tar -T tree-files.txt
```

```bash
# In WSL: a fresh copy, then the runner on four CPUs, as CI's 4-vCPU runner.
rm -rf ~/tree && mkdir ~/tree && tar -xf <path of tree.tar under /mnt/c> -C ~/tree && cd ~/tree
taskset -c 0-3 <venv>/bin/python -u -m benchmarks.test_suite --out output/test_suite/linux \
  --batch-size 8 --markers slow --isolate tests/test_ore_parity_sweep.py
```

A run longer than a few minutes outlives a terminal: start the script detached from Windows
(`Start-Process wsl.exe -WindowStyle Hidden -ArgumentList "-e","bash","<script under /mnt/c>"`;
a `nohup` inside `wsl.exe -e` dies when `wsl.exe` exits), and watch `free -m` beside it, not only
the log. Two full suites at once, one on each side, have taken down both.

## The golden snapshot

```bash
python -m benchmarks.snapshot take --out output/snapshot/before            # this checkout
python -m benchmarks.snapshot take --tree <worktree of HEAD> --out output/snapshot/head
python -m benchmarks.snapshot compare output/snapshot/head output/snapshot/before
python -m benchmarks.snapshot list --greeks                                # the jobs
```

`take` runs a fixed list of jobs through the run API (`engine.run.run`) on the shared portfolio
and market (today's values, the float64, float32 and bfloat16 exposure cubes, Hull-White, the
Jamshidian European, market risk with options recalibrated and fixed, the calibration; with
`--greeks`, bump and AD Greeks on ORE's engines, the tests' small grid and the Jamshidian
European) and saves every output array, with a manifest naming the commit, whether the tree was
dirty, the `engine` package imported and each job's time. `compare` judges each array within a
margin: float64 1e-10 and float32 1e-4 of the array's scale, a Greek of its trade's value. It
exits 0 when every array is within the margin, 1 when any is outside, 2 when the key sets
differ. `--tree PATH` snapshots another checkout (a `git worktree add --detach` of HEAD, say)
with this tool's job list in a fresh process, and refuses if `engine` does not come from PATH.
The module docstring has the details, the Windows worktree commands included.

Timings (Windows, 24-core desktop, CPU, 2026-12-09): without `--greeks`, 599 arrays of 13 jobs
in 190 s from an empty persistent cache and 178 s warm; with `--greeks`, 953 arrays of 21 jobs
in 376 s cold and 301 s warm, at a ~9.8 GB working set. Two snapshots of one tree on one machine
are identical array for array (checked the same day, both ways); a float64 array can differ by
an ulp between machines or batch shapes, which the margin allows.

`tests/test_snapshot_tool.py` runs one job and the comparison in the fast tier, so a change to
the run API breaks the tool's test rather than the next verification.

## The device study's output contract

Run from the checkout with the pinned environment in `constraints.txt`:

```powershell
.venv/Scripts/python.exe -m tests.support.device_timing --out output/device-timing/local
```

The defaults are a smoke study: 128 and 512 scenarios, seeds 1, 2 and 3, the single swap
and the five-trade market-risk portfolio, CPU/GPU/TPU, and every format. Every requested point appears in the report, including unavailable devices,
timeouts, compilation failures and formats that miss the numerical tolerance. Use a new,
empty output directory for each collection. Never run competing jobs when measuring speed.

For an NVIDIA GPU use Linux/WSL2 and the pinned `gpu` environment. GPU FP8 is native by
default on capable hardware. `--gemm auto` keeps inherited settings for all formats;
`--gemm default` explicitly restores the compiler's default emitter.
`--gemm cublas` explicitly selects cuBLAS for every GPU format. The report records flags
and dispatch. BF16/FP8 on CPU are emulated. A missing backend remains unmeasured.
Native dispatch alone is not hardware proof; retain lowering and trace qualification.

The RTX 5060 / JAX 0.10.2 compiler faults are explicit **local test configuration**:

```bash
XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
JAX_RISK_EMULATE_PRODUCTS=bfloat16_3x \
python -m tests.support.precision_devices --platform gpu --out output/precision_devices/local-device
```

This keeps FP8 native through cuBLAS and emulates BF16_3x for its local vector-fusion fault.
Neither override is a project default. `JAX_RISK_EMULATE_PRODUCTS` accepts comma-separated
compute formats; a base name includes its `_1x` variant. Set it before tracing in a fresh
process. The report records emulated dispatch and the environment; incompatible execution
settings cannot be merged into one campaign. Default compiler failures remain failures.
See the [routing change and validation](../compliance/precision-research/2026-10-21/README.md).

The command does not initialize a multi-host JAX worker set; cluster qualification remains I-61.
Every worker explicitly selects its requested device, verifies the devices holding its
outputs, and refuses disabled JIT. An inherited `JAX_DEFAULT_DEVICE` cannot substitute CPU
execution for an accelerator point.

The small workloads reuse `tests.support.precision_campaigns.market_risk`: a payer swap alone,
or payer/receiver swaps, a European, a fixed-LGM Bermudan and a bond on the sloped USD
two-curve market. The Bermudan uses the existing measured coarse grid (8 points per
standard deviation, 3 deviations). These are synthetic research inputs, and they do not
establish accuracy for options recalibrated in every scenario: `american_swaptions` does that.
Shock generation is FP64 on the CPU for every row, so each device gets the same shocks. Scenario PV
means the P&L's anchor plus reported P&L, not an independent FP64 today's PV. Greeks are not
requested by these workloads.

### The device study's evidence and timing

- `report.md` joins named trade/portfolio errors, cold/compile/warm whole-job times,
  device allocator peaks, dispatch and equal-accuracy results.
- `comparison.json` retains exact workload and precision settings, seed identities,
  every warm duration, compile counts, source digests, library/platform versions, flags,
  CPU model/count/affinity, visible-device and thread-control settings,
  realized storage, warnings, per-device memory counters, per-seed errors and empirical
  reference sampling diagnostics. `manifest.json` is the complete requested matrix.
- Each point has `result.json`, a persistent `worker.log`, and per-seed `.npz` snapshots
  containing scenario shifts and named observable outputs. Keep the collection together
  when moving it; file references inside each point are relative.

Each point is a fresh process with persistent compilation caching off. Cold includes the
first whole job and its compilation; backend compile seconds are a subset of cold.
Startup, imports and campaign construction are outside cold. Other seeds reuse those
shapes; any warm compilation invalidates that timing. Different counts and formats are
intentional specializations. CPU Sobol scenario generation, host preparation, calibration,
conversions, transfers, reductions and all required host output copies are timed.
Compression and report IO are outside the clock. Device peak is the maximum of per-device
allocator high-water marks over all seeds, including compilation; it is neither host RSS
nor a sum of simultaneous device peaks. Missing counters are explicitly unavailable.

Inputs must match exactly before numerical comparison. Output comparisons preserve names
and shapes and report max absolute error, RMS, signed bias and relative error using the
reference array's largest absolute value. At zero scale relative error is undefined;
absolute error remains. The displayed engineering check is `atol + rtol * reference_scale`
(`--atol 1e-8 --rtol 1e-4` by default), **not** A-11 statistical acceptance, an ORE parity
certificate or a native-device qualification. FP64/FP32 cross-device checks can be tightened
with these flags. Non-finite outputs fail. At least 128 scenarios are required; tied P&Ls can still leave an empty strict 99% ES tail and make ES unavailable. Small counts remain smoke tests, not tail-accuracy evidence.

The equal-accuracy calculation reuses `tests.support.precision_timing`: multi-seed RMS
against CPU FP64's mean at the largest measured count, log interpolation only within
measured counts, and explicit `not reached` results. The finite FP64 mean is not truth.
Without explicit independent references, shared seeds make reference/candidate errors
dependent. Explicit `--reference-seeds` must be disjoint; reference SE and count-to-count
changes are retained, and unresolved equal-accuracy speedups are marked. Neither mode
claims validated confidence intervals. Fixed entries excluded
by that estimator still appear in matched comparisons. A figure’s zero mean/scale can make
relative equal-accuracy estimation unavailable; its absolute matched errors remain.

For meaningful timing, use more seeds and counts from 65,536 upward as memory permits:

```bash
python -m tests.support.device_timing --out output/device-timing/research --backends cpu gpu \
  --paths 65536 131072 262144 --seeds 1 2 3 4 5 6 7 8
```

Collections made on different machines can be joined without rerunning the engine:

```bash
python -m tests.support.device_timing --merge cpu-collection gpu-collection --out joined
```

Run the CPU reference in one collection (`--backends cpu`) and accelerators in another
(`--backends gpu tpu`); each can emit a partial report until joined. A missing CPU reference
is explicitly unmeasured and the command exits 1. Duplicate points and different workload,
source digests, versions or seed identities are refused. Identical CPU-generated shifts are
verified in snapshots, including across operating systems; a difference is unmeasured,
never folded into precision error. Source digests cover the engine and supporting tooling,
so save the matching source checkout, including local changes, with published evidence.

Exit 0 means collection/reporting completed, including numerical misses and explicitly
unavailable hardware. Exit 1 means failures, warm compilation or unavailable comparisons
on measured points. Partial JSON/Markdown reports are refreshed after each completed point.
This command is a checkout research tool, not part of the installed engine API.

## Recorded implementation research

The [2026-10-20 research collection](../compliance/precision-research/2026-10-20/README.md)
contains refreshed original campaigns, 4M/32-seed single-swap accuracy, larger exposure,
stress/grid holdouts, independent ORE checks, local native execution and complete-suite
evidence. All collection timings are diagnostic because work overlapped and the host was
suspended; no speed claim follows. H100 and TPU remain unmeasured.

For a separate warm engine capture on H100 after numerical/device qualification:

```bash
python compliance/precision-research/2026-10-20/reproduction/warm_native_trace.py \
  --out output/warm_native_trace/h100 --expected-device H100 --paths 512
```

The script warms the exact workload objects before each trace and fails if compilation
occurs inside capture. It retains twelve base/single-pass workload traces by default.
Execution evidence does not establish financial accuracy or controlled performance.
