"""
The golden snapshot tool (`benchmarks/snapshot.py`) keeps working as the run API moves: it is
committed so that an API change breaks this test instead of leaving the next change's verifier
to rewrite the script.

  * every job of its list is a valid run request (`validate_run`, no JAX work);
  * one tiny job, snapshotted, compares identical with itself; a planted 1e-6 change to a float64
    array is outside the margin, named with its group; different key sets are their own outcome;
  * `--tree` refuses a checkout whose `engine` package it cannot import from there.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks import snapshot
from engine.run import validate_run

TINY = "cal64"  # the calibration alone: ~2 s


def test_every_job_is_a_valid_run_request():
    jobs = snapshot.jobs(greeks=True)
    assert TINY in jobs and len(jobs) == len(set(jobs))
    for name, job in jobs.items():
        validate_run(job.request)


def test_greeks_are_only_taken_on_request():
    assert not any(job.greeks for job in snapshot.jobs(greeks=False).values())
    assert any(job.greeks for job in snapshot.jobs(greeks=True).values())


def test_a_snapshot_is_identical_to_itself_and_a_planted_change_is_outside_the_margin(tmp_path, capsys):
    out = tmp_path / "snap"
    assert snapshot.main(["take", "--jobs", TINY, "--out", str(out)]) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    with np.load(out / "snapshot.npz") as data:
        arrays = dict(data)
    assert manifest["arrays"] == len(arrays) > 0 and manifest["jobs"] == [TINY]
    assert {"commit", "dirty", "timings", "engine"} <= manifest.keys()
    capsys.readouterr()

    assert snapshot.main(["compare", str(out), str(out)]) == 0
    assert "outside margin: 0" in capsys.readouterr().out

    key = f"{TINY}/calibration/USD/sigma/values"
    assert arrays[key].dtype == np.float64
    arrays[key] = arrays[key] * (1.0 + 1e-6)
    np.savez(tmp_path / "planted.npz", **arrays)
    assert snapshot.main(["compare", str(out), str(tmp_path / "planted.npz")]) == 1
    printed = capsys.readouterr().out
    assert f"outside margin  {key}" in printed and f"groups outside the margin: {TINY}" in printed

    del arrays[key]
    np.savez(tmp_path / "missing.npz", **arrays)
    assert snapshot.main(["compare", str(out), str(tmp_path / "missing.npz")]) == 2
    assert key in capsys.readouterr().out


def test_greeks_are_judged_against_their_trades_value():
    npv = np.array([1e6, 2e3])
    reference = {"j/portfolio/base_npv_per_trade": npv, "j/portfolio/greeks/1/theta": np.array([0.5])}
    # 1e-8 of the Greek itself, 2.5e-12 of its trade's value: within the margin.
    candidate = dict(reference, **{"j/portfolio/greeks/1/theta": np.array([0.5 + 5e-9])})
    rows = snapshot.compare_arrays(reference, candidate)
    assert rows["j/portfolio/greeks/1/theta"].status == "within margin"
    assert rows["j/portfolio/greeks/1/theta"].scale == 2e3


@pytest.mark.slow
def test_tree_snapshots_a_checkout_in_a_fresh_process(tmp_path):
    root = Path(snapshot.__file__).resolve().parents[1]
    assert snapshot.main(["take", "--jobs", TINY, "--tree", str(root), "--out", str(tmp_path / "tree")]) == 0
    assert snapshot.main(["take", "--jobs", TINY, "--out", str(tmp_path / "here")]) == 0
    manifest = json.loads((tmp_path / "tree" / "manifest.json").read_text(encoding="utf-8"))
    assert Path(manifest["engine"]) == root / "engine" and Path(manifest["tree"]) == root
    assert snapshot.main(["compare", str(tmp_path / "here"), str(tmp_path / "tree")]) == 0


def test_tree_refuses_a_checkout_without_its_own_engine(tmp_path, capfd):
    assert snapshot.main(["take", "--jobs", TINY, "--tree", str(tmp_path), "--out", str(tmp_path / "out")]) != 0
    assert "not under" in capfd.readouterr().err
    assert not (tmp_path / "out" / "snapshot.npz").exists()
