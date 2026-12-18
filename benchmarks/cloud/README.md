# The benchmark on Google Cloud

The Linux test suite, ORE's baselines and the device comparisons (`python -m benchmarks.comparison`)
on a CPU machine, one H100 and one TPU v6e. The CPU machine's API coordinates: it holds ORE's runs and
sends each GPU or TPU variant to that machine's API (`JAX_RISK_BACKENDS`, decision A-31). Every machine
copies its `out/` folder to the experiment's bucket folder every five minutes.

**Spending is bounded by each machine's own time limit**: created with `--max-run-duration` and
`--instance-termination-action=DELETE`, Google deletes it then, whatever happens to the scripts or to
whoever started them. The limits below add up to the budget; budget alerts, where the account has
them, only send email.

| Machine | Type | Pricing | Limit | Work |
|---|---|---|---|---|
| CPU | `c3-standard-44` | on demand (ORE's baselines take hours: no preemption) | 8 h | Linux tests, ORE's baselines, CPU float64, I-133 |
| H100 | `a3-highgpu-1g` | spot (no on-demand quota); results copied after every run | 3 h | GPU variants |
| TPU v6e | `ct6e-standard-1t` | on demand | 3 h | TPU variants |

## The steps (from a machine with `gcloud`, signed in)

```bash
PROJECT=project-compsci-484414
SA=risk-engine-alex-dev@$PROJECT.iam.gserviceaccount.com
RUN=gs://project-compsci-484414-risk-engine-alex-dev/experiments/$(date -u +%Y%m%d-%H%M)-benchmark

# 1. The source as it is (tracked and untracked files, not ignored ones), once, for every machine.
git ls-files -co --exclude-standard -z | xargs -0 tar -czf source.tar.gz
gcloud storage cp source.tar.gz "$RUN/source.tar.gz"

# 2. A machine: its role, the experiment's folder, this script as its startup script, its time limit.
create() {  # name zone type role hours [more gcloud flags]
  gcloud compute instances create "$1" --project=$PROJECT --zone="$2" --machine-type="$3" \
    --service-account=$SA --scopes=cloud-platform --boot-disk-size=200GB \
    --max-run-duration="$5h" --instance-termination-action=DELETE \
    --metadata=role="$4",bucket-folder="$RUN" --metadata-from-file=startup-script=benchmarks/cloud/vm.sh "${@:6}"
}
create alex-bench-cpu us-east1-b c3-standard-44 cpu 8 --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud

# 3. Steps on a machine, each in the background, its log and status in out/ (and so in the bucket).
on() { gcloud compute ssh "$1" --zone="$2" --project=$PROJECT --command="sudo bash /opt/risk/JAX_Risk_Engine/benchmarks/cloud/vm.sh ${*:3}"; }
gcloud storage cat "$RUN/cpu/ready.txt"           # setup done (about 15 minutes)
on alex-bench-cpu us-east1-b smoke
on alex-bench-cpu us-east1-b tests-fast
on alex-bench-cpu us-east1-b ore                  # ORE's baselines and CPU float64/float32: hours
```

Once ORE's baselines are done, the accelerators, each with its smoke test first (a failure: delete it):

```bash
create alex-bench-h100 us-central1-c a3-highgpu-1g gpu 3 --provisioning-model=SPOT --maintenance-policy=TERMINATE \
  --image-family=debian-12 --image-project=debian-cloud
create alex-bench-tpu us-south1-a ct6e-standard-1t tpu 3 --maintenance-policy=TERMINATE \
  --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e --image-project=ubuntu-os-accelerator-images
on alex-bench-h100 us-central1-c smoke --expected-gpu H100
on alex-bench-tpu us-south1-a smoke
H100_IP=$(gcloud compute instances describe alex-bench-h100 --zone=us-central1-c --format='value(networkInterfaces[0].networkIP)')
TPU_IP=$(gcloud compute instances describe alex-bench-tpu --zone=us-south1-a --format='value(networkInterfaces[0].networkIP)')
printf '{"gpu": "http://%s:8000", "tpu": "http://%s:8000"}' "$H100_IP" "$TPU_IP" > backends.json
gcloud compute instances add-metadata alex-bench-cpu --zone=us-east1-b --metadata-from-file=backends=backends.json
on alex-bench-cpu us-east1-b backends            # the API again, sending GPU and TPU runs there
on alex-bench-cpu us-east1-b devices gpu:float64 gpu:float32 gpu:bfloat16 gpu:float8_e4m3fn \
  tpu:float32 tpu:bfloat16 tpu:float8_e4m3fn
```

Then the accelerators are deleted (`gcloud compute instances delete ...`), and on the CPU machine
`tests-slow` and `i133`. Everything is in the bucket folder: `gcloud storage cp -r "$RUN" .`. Delete
the CPU machine when its last step is done; its time limit deletes it otherwise.

A run of another machine is copied into the CPU machine's queue when it finishes, with its timing, so
the comparison documents stand when the accelerators are gone. Each step's status file holds its exit
code: 0 for done, 1 for a run that missed (see the report), anything else a failure.

The cost is the machines' rates times their time from creation to deletion; the bucket's storage
is cents.
