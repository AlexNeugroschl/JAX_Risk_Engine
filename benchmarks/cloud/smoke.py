"""A two-minute check of a benchmark machine (benchmarks/cloud/README.md): one small float32 run on
the machine's backend through its own API, which must finish on that backend's devices.

    python -m benchmarks.cloud.smoke cpu|gpu|tpu [--api http://localhost:8000] [--expected-gpu H100]

Exit 0 when it did; else the reason, so a machine that cannot run is deleted before it costs more.
"""
import argparse
import sys
import time


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m benchmarks.cloud.smoke", description=__doc__.split("\n\n")[0])
    parser.add_argument("backend", choices=("cpu", "gpu", "tpu"))
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--expected-gpu")
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args(argv)

    import httpx
    from engine.api.app import keep_jax_on_the_cpu

    keep_jax_on_the_cpu()
    from benchmarks.comparison import request_body
    from tests.support.precision_campaigns import COMPARISON_CAMPAIGNS

    with httpx.Client(base_url=args.api, timeout=60, trust_env=False) as client:
        body = request_body(COMPARISON_CAMPAIGNS["comparison_single"](), 128, 1)
        body["config"]["precision"] = client.get("/precision/formats").json()["float32"]
        body["config"]["execution"] = {**body["config"]["precision"].pop("execution"), "backend": args.backend}
        response = client.post("/runs", json=body)
        if response.status_code != 202:
            sys.exit(f"the API refused the run: {response.status_code} {response.text}")
        run_id, deadline = response.json()["run_id"], time.monotonic() + args.timeout
        while (status := client.get(f"/runs/{run_id}", params={"wait": 30}).json())["status"] in ("pending", "running"):
            if time.monotonic() > deadline:
                sys.exit(f"the run did not finish in {args.timeout} s")
        if status["status"] != "done":
            sys.exit(f"the run {status['status']}: {status.get('error')}")
        report = status["result"]["market_risk"]["precision"]
        print(f"done in {status['finished_at'] - status['started_at']:.1f} s on {report['devices']} ({report['backend']}), "
              f"products {report['products']}")
        if report["backend"] != args.backend:
            sys.exit(f"it ran on {report['backend']}, not {args.backend}")
        if args.expected_gpu and not all(args.expected_gpu.lower() in d.lower() for d in report["devices"]):
            sys.exit(f"it ran on {report['devices']}, not {args.expected_gpu}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
