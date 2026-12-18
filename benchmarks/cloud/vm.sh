#!/usr/bin/env bash
# A benchmark machine on Google Cloud (benchmarks/cloud/README.md). As the startup script (no
# argument) it sets the machine up once: the source from the experiment's bucket folder, Python 3.11
# and the engine with its backend's extra, and the API serving on port 8000; at every boot it starts
# copying `out/` to the bucket every five minutes. With a step (`vm.sh <step> [arguments]`) it runs
# that step as a unit of its own, so it outlives the SSH session: its log `out/<step>.log`, then its
# exit code `out/<step>.status`.
#
# The machine's metadata: `role` (cpu, gpu or tpu), `bucket-folder` (the experiment's), and on the
# CPU machine `backends` (the hosts of the other backends, for the `backends` step).
set -uo pipefail

ROOT=/opt/risk
OUT=$ROOT/out
SRC=$ROOT/JAX_Risk_Engine
PY=$SRC/.venv/bin/python
meta() { curl -fs -H "Metadata-Flavor: Google" \
  "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
ROLE=$(meta role)
BUCKET=$(meta bucket-folder)
SYNC="gcloud storage rsync --recursive $OUT $BUCKET/$ROLE --quiet"

setup() {
  exec >> "$OUT/setup.log" 2>&1
  echo "setup $(date -u +%FT%TZ) role=$ROLE"
  apt-get update -q && apt-get install -y -q python3-venv ca-certificates curl
  if [ "$ROLE" = gpu ] && ! nvidia-smi > /dev/null 2>&1; then
    curl -fsL https://storage.googleapis.com/compute-gpu-installation-us/installer/latest/cuda_installer.pyz \
      -o "$ROOT/cuda_installer.pyz"
    # The installer may reboot; this script then runs again at boot and resumes here.
    python3 "$ROOT/cuda_installer.pyz" install_driver --installation-mode=repo --installation-branch=prod || exit 1
  fi
  if [ ! -x "$PY" ]; then
    mkdir -p "$SRC" && gcloud storage cp "$BUCKET/source.tar.gz" "$ROOT/" && tar -xzf "$ROOT/source.tar.gz" -C "$SRC"
    python3 -m venv "$ROOT/bootstrap" && "$ROOT/bootstrap/bin/pip" install -q uv
    "$ROOT/bootstrap/bin/uv" python install 3.11
    (cd "$SRC" && "$ROOT/bootstrap/bin/uv" venv --python 3.11 --seed .venv)
    extra=$([ "$ROLE" = cpu ] && echo "api,dev" || echo "api,dev,$ROLE")
    (cd "$SRC" && "$PY" -m pip install -q -c constraints.txt -e ".[$extra]") || exit 1
  fi
  "$PY" -VV > "$OUT/python.txt"; "$PY" -m pip freeze > "$OUT/packages.txt"; uname -a > "$OUT/os.txt"
  [ "$ROLE" = gpu ] && nvidia-smi > "$OUT/nvidia-smi.txt"
  serve && echo "ready $(date -u +%FT%TZ)" > "$OUT/ready.txt"
  $SYNC
}

# The API on port 8000 (reachable inside the project's network only), its queue on this machine,
# the worker it spawns on this machine's backend. On the CPU machine the worker splits the CPU into
# devices, and runs for other backends go to the hosts of the `backends` metadata.
serve() {
  systemctl stop risk-api 2> /dev/null; systemctl reset-failed risk-api 2> /dev/null
  local env=(--setenv=JAX_RISK_JOB_QUEUE="$ROOT/queue/jobs.sqlite3" --setenv=JAX_RISK_RETENTION_DAYS=off
             --setenv=HOME=/root)
  if [ "$ROLE" = cpu ]; then
    env+=(--setenv=XLA_FLAGS="--xla_force_host_platform_device_count=16")
    backends=$(meta backends) && env+=(--setenv=JAX_RISK_BACKENDS="$backends")
  fi
  systemd-run --unit=risk-api --working-directory="$SRC" "${env[@]}" \
    "$PY" -m uvicorn ui.app:app --host 0.0.0.0 --port 8000
  for _ in $(seq 90); do curl -fs localhost:8000/health > /dev/null && return 0; sleep 2; done
  echo "the API did not start" >&2; return 1
}

# A step as a unit of its own: its output to `out/<name>.log`, then its exit code, then a copy out.
step() {
  local name=$1; shift
  systemctl reset-failed "risk-$name" 2> /dev/null
  systemd-run --unit="risk-$name" --working-directory="$SRC" --setenv=HOME=/root \
    bash -c '"$@" > "'"$OUT/$name.log"'" 2>&1; echo $? > "'"$OUT/$name.status"'"; '"$SYNC" _ "$@"
}

mkdir -p "$OUT" "$ROOT/queue"
case "${1:-setup}" in
  setup)
    systemctl is-active --quiet risk-sync || \
      systemd-run --unit=risk-sync bash -c "while true; do sleep 300; $SYNC; done"
    if [ -f "$OUT/ready.txt" ]; then serve; else setup; fi ;;
  # A two-minute check of the backend: one small float32 run through the API, on its devices.
  smoke) shift; step smoke "$PY" -m benchmarks.cloud.smoke "$ROLE" "$@" ;;
  tests-fast) step tests-fast "$PY" -m pytest -m "not slow" -n auto -q -p no:cacheprovider ;;
  tests-slow) step tests-slow "$PY" -m benchmarks.test_suite --out "$OUT/tests-slow" --markers slow --jobs 4 ;;
  # ORE's baselines, kept in this machine's queue for `devices`, with the CPU's float64 and float32.
  ore) step ore "$PY" -m benchmarks.comparison --api http://localhost:8000 --out "$OUT/ore" \
         --workloads american_swaptions american_exposure --paths 2048 --seeds 1 --variants cpu:float64 cpu:float32 \
         --ore --repeats 1 --timeout 30000 ;;
  # The API again, with the `backends` metadata the accelerators' hosts are in.
  backends) serve ;;
  # The devices' comparison against ORE's runs of `ore`: `vm.sh devices gpu:float32 gpu:bfloat16 ...`.
  devices) shift; step devices "$PY" -m benchmarks.comparison --api http://localhost:8000 --out "$OUT/devices" \
             --workloads american_swaptions american_exposure --paths 2048 --seeds 1 --variants cpu:float64 "$@" \
             --ore-from "$OUT/ore" --repeats 1 --timeout 20000 ;;
  # I-133: the recalibrated options' campaign again, the evidence table regenerated, both copied out.
  i133) step i133 sh -c "'$PY' -m tests.support.precision_campaigns market_risk_calibrated && \
                         '$PY' -m tests.support.precision_evidence && mkdir -p '$OUT/i133' && \
                         cp compliance/precision-measurements/market_risk_calibrated.* \
                            compliance/precision-evidence.md engine/precision/evidence.json '$OUT/i133/'" ;;
  sync) $SYNC ;;
  *) echo "unknown step $1" >&2; exit 2 ;;
esac
